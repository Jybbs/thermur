"""
Defines the fixtures the task tests share, the loader that imports a task
script, the copy of the `lock` tasks, and the `docs/` folder each `site`
task runs from, each described where it is defined.
"""

from collections.abc  import Callable
from common.edits     import committed, executable
from common.stand_ins import StandIn
from importlib.util   import module_from_spec, spec_from_file_location
from pathlib          import Path
from pytest           import Config, MonkeyPatch, fixture
from types            import ModuleType

from thermur.repo.checkout import Checkout


@fixture(scope="session")
def load_task(pytestconfig: Config) -> Callable[[str], ModuleType]:
    """
    Imports a task script as a module, so a test calls what the script
    declares directly.

    Returns:
        A loader taking a path under the worktree root.
    """
    def load(path: str) -> ModuleType:
        """
        Imports the script at `path` under the worktree root as a module
        named for its file stem.
        """
        spec   = spec_from_file_location(Path(path).stem, pytestconfig.rootpath / path)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    return load


@fixture
def lock_copy(
    monkeypatch  : MonkeyPatch,
    pytestconfig : Config,
    stand_in     : Callable[[str, str], StandIn],
    tmp_path     : Path
) -> Path:
    """
    Copies the `lock` tasks, the library they source, `.mise/config.toml`,
    `.mise/mise.lock`, and `pyproject.toml` into `tmp_path`, keeping each
    file's mode, names the copy as the root a task sources its library from,
    clears any `AUDIT_IGNORE` list the environment sets, and puts a stand-in
    `uv` that reports `uv.lock` current, a stand-in `cargo` that reports
    `Cargo.lock` current, a stand-in `bun` that reports `docs/bun.lock`
    current, and a stand-in `gh` that lists no patched release ahead on
    the path.

    Returns:
        The copy's root.
    """
    (tmp_path / ".mise/tasks").mkdir(parents=True)
    for path in (
        ".mise/config.toml", ".mise/lib", ".mise/mise.lock",
        ".mise/tasks/lock", "pyproject.toml"
    ):
        (pytestconfig.rootpath / path).copy(tmp_path / path, preserve_metadata=True)

    monkeypatch.delenv("AUDIT_IGNORE", raising=False)
    monkeypatch.setenv("MISE_PROJECT_ROOT", str(tmp_path))
    stand_in("bun", "exit 0")
    stand_in("cargo", "exit 0")
    stand_in("gh", "exit 0")
    stand_in("uv", "exit 0")
    return tmp_path


@fixture
def site(stand_in: Callable[[str, str], StandIn], tmp_path: Path) -> Path:
    """
    Writes a `docs/` folder holding an empty `.vitepress`, an empty `kit`,
    a front page, and a `node_modules/.bin` holding a stand-in for each tool
    a `site` task runs, each printing its own name and every argument it
    receives, beside an empty `tests/kit`, `tests/scripts`, and `tests/site`
    and a module under `src`, and commits the folders and the module to
    `main` in a git repository of their own under a `repository` folder, so
    a file beside that folder lies outside the repository. Puts a stand-in
    `bun` on the path that hands `bun --bun vitest` to the `vitest` under
    `node_modules/.bin` and exits `1` on any other command.

    Returns:
        The `docs/` folder, which every `site` task runs from.
    """
    stand_in(
        "bun",
        '[ "$1 $2" = "--bun vitest" ] || exit 1\n'
        "shift 2\n"
        'exec node_modules/.bin/vitest "$@"'
    )
    root = tmp_path / "repository"
    for folder in (
        "docs/.vitepress", "docs/kit", "docs/pages",
        "tests/kit", "tests/scripts", "tests/site"
    ):
        (root / folder).mkdir(parents=True)
    for tool in ("knip", "oxlint", "tsc", "vitepress", "vitest"):
        executable(
            root / "docs/node_modules/.bin" / tool,
            '#!/bin/sh\nprintf "%s\\n" "$(basename "$0")" "$@"\n'
        )
    (root / "docs/pages/index.md").write_text("# Thermur\n", encoding="utf-8")
    (root / "src").mkdir()
    (root / "src/flock.py").write_text("", encoding="utf-8")
    committed(Checkout(root=root))

    return root / "docs"
