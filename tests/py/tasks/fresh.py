"""
Pins that each test and check task declaring `sources` skips its run while
every file it reads is unchanged, and runs again once one of them changes or
a reader adds an argument, by running each through `mise run` twice over a
scratch root holding stand-ins for the programs it starts.
"""

from collections.abc  import Callable
from common.edits     import executable
from common.stand_ins import StandIn
from pathlib          import Path
from pytest           import Config, MonkeyPatch, fixture, mark, param
from shutil           import which
from subprocess       import run
from tomllib          import loads as from_toml

MISE  = which("mise")
CHECK = (
    ".mise/config.toml", ".mise/mise.lock", ".mise/tasks/py/format", "pyproject.toml",
    "src/flock.py", "tests/py/flock.py", "uv.lock"
)
LINKS = (
    ".github/CONTRIBUTING.md", ".github/README.md", ".mise/config.toml",
    ".mise/mise.lock", "LICENSE", "docs/.vitepress/dist/index.html",
    "docs/.vitepress/lib/paths.ts", "docs/bun.lock", "docs/mathematical-framework.md",
    "docs/package.json", "pyproject.toml"
)
LINT = (
    "docs/.vitepress/lib/paths.ts", "tests/site/config.test.ts", "docs/bun.lock",
    "docs/kit/src/index.ts", "tests/kit/motion/gate.test.ts", "docs/package.json"
)
LOCK = (
    ".cargo/config.toml", ".mise/config.toml", ".mise/lib/lockfiles.sh",
    ".mise/lib/pins.py", ".mise/mise.lock", ".mise/tasks/lock/check",
    "Cargo.lock", "Cargo.toml", "crate/Cargo.toml",
    "crate/pyproject.toml", "docs/bun.lock", "docs/bunfig.toml",
    "docs/kit/package.json", "docs/package.json",
    "pyproject.toml", "uv.lock"
)
PROGRAMS = (
    "cargo", "coverage", "hk", "lychee", "mise",
    "node", "prose", "pytest", "zizmor"
)
RUST = (
    ".cargo/config.toml", ".mise/config.toml", ".mise/tasks/rs/check",
    ".mise/tasks/rs/test", "Cargo.lock", "Cargo.toml",
    "crate/Cargo.toml", "crate/src/flight.rs"
)
SKIPPED = "sources up-to-date, skipping"
TOOLS   = ("knip", "oxlint", "tsc", "vitepress", "vitest")
VET     = (
    ".github/actions/provision/action.yml", ".github/workflows/ci.yml",
    ".mise/config.toml", ".mise/mise.lock"
)

PY = (
    ".gitattributes", ".github/workflows/ci.yml", ".gitignore",
    "CITATION.cff", "LICENSE", "NOTES.md",
    "docs/.vitepress/lib/rendered/identity.json", "docs/pages/index.md",
    *CHECK
)
SITE = (
    *LINT,
    "docs/pages/index.md", ".github/README.md", ".gitignore",
    ".mise/mise.lock", "docs/mathematical-framework.md", "pyproject.toml",
    "src/thermur/identity/fonts/stand-in.woff2", "uv.lock"
)

TASKS = [
    param(task, files, edited, id=f"{task}-{edited}")
    for task, files in (
        ("py:check",       CHECK),
        ("py:coverage",    PY),
        ("py:test",        PY),
        ("repo:vet",       VET),
        ("rs:check",       RUST),
        ("rs:test",        RUST),
        ("site:coverage",  SITE),
        ("site:links",     LINKS),
        ("site:lint",      LINT),
        ("site:test",      SITE),
        ("site:typecheck", (*LINT, ".gitignore"))
    )
    for edited in files
]


@fixture
def scratch(
    monkeypatch  : MonkeyPatch,
    pytestconfig : Config,
    stand_in     : Callable[[str, str], StandIn],
    tmp_path     : Path
) -> Path:
    """
    Copies `.mise/config.toml`, `.mise/lib`, and every task script into
    `tmp_path`, keeping each file's mode, trusts the copy as `trusted`
    does, and puts a stand-in that exits `0` on the path for each program
    the tasks start, a `bun` that writes `node_modules` where it runs, and
    one for each tool under `docs/node_modules/.bin`, printing the line a
    suite task reads as a test file listed. Creates `tests/scripts`, which
    `site:typecheck` searches, under the `tests` folder where `site:install`
    links the site's packages even for `site:links`.

    Returns:
        The root of the copy.
    """
    (tmp_path / ".mise").mkdir()
    (tmp_path / "tests/scripts").mkdir(parents=True)
    for path in (".mise/config.toml", ".mise/lib", ".mise/tasks"):
        (pytestconfig.rootpath / path).copy(tmp_path / path, preserve_metadata=True)

    trusted(monkeypatch, tmp_path)
    for program in PROGRAMS:
        stand_in(program, "exit 0")
    stand_in("bun", "mkdir -p node_modules")
    for tool in TOOLS:
        executable(
            tmp_path / "docs/node_modules/.bin" / tool,
            "#!/bin/sh\necho listed\n"
        )
    return tmp_path


def mise_run(root: Path, *arguments: str) -> str:
    """
    Runs the `mise` found before any stand-in shadows it with `run` and
    `arguments` from `root`, failing on a nonzero exit, and reads what it
    printed.
    """
    done = run(
        [MISE, "run", *arguments],
        capture_output = True,
        cwd            = root,
        text           = True
    )
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout + done.stderr


@mark.parametrize("script", ("repo/audit.py", "site/cruft"))
def test_a_task_declares_no_sources_since_a_passing_run_prints_warnings(
    pytestconfig : Config,
    script       : str
):
    """
    Asserts that `repo:audit` and `site:cruft` declare no `sources`, since
    a run that exits `0` still prints each warning its checks make, which a
    skip would hide.
    """
    task = pytestconfig.rootpath / ".mise/tasks" / script

    assert "MISE sources" not in task.read_text(encoding="utf-8")


@mark.parametrize(
    ("task", "commands"),
    [
        param(
            "rs:check",
            [
                "cargo fmt --all --check",
                "cargo clippy --all-targets --locked --workspace -- --deny warnings"
            ],
            id = "check"
        ),
        param(
            "rs:test",
            ["cargo test --locked --workspace radio -- --exact"],
            id = "test"
        )
    ]
)
def test_rust_tasks_check_the_locked_workspace(
    commands : list[str],
    scratch  : Path,
    stand_in : Callable[[str, str], StandIn],
    task     : str
):
    """
    Asserts that the checks cover every target and that the test task
    forwards a selection to the locked workspace.
    """
    cargo     = stand_in("cargo", "exit 0")
    arguments = ("--", "radio", "--", "--exact") if task == "rs:test" else ()
    mise_run(scratch, task, *arguments)
    assert cargo.commands == commands


@mark.parametrize(("task", "files", "edited"), TASKS)
def test_a_task_skips_while_unchanged_and_reruns_on_a_change_or_an_argument(
    edited  : str,
    files   : tuple[str, ...],
    scratch : Path,
    task    : str
):
    """
    Asserts that a second `mise run` of the task over an unchanged root
    prints that its sources are up to date and skips, and that a run after
    any one file it reads changes, or a run with an argument a reader adds,
    runs it again.
    """
    for file in files:
        (scratch / file).parent.mkdir(exist_ok=True, parents=True)
        if not (scratch / file).exists():
            (scratch / file).write_text("{}\n", encoding="utf-8")

    skipped = f"[{task}] {SKIPPED}"

    assert skipped not in mise_run(scratch, task)
    assert skipped in mise_run(scratch, task)

    with (scratch / edited).open("a", encoding="utf-8") as appended:
        appended.write("\n")
    assert skipped not in mise_run(scratch, task)
    assert skipped in mise_run(scratch, task)

    assert skipped not in mise_run(scratch, task, "--", "--marker")


@mark.parametrize("edited", LOCK)
@mark.parametrize(
    "mise",
    ['case "$1" in ls) echo "$PINS";; ls-remote) echo 1;; esac'],
    indirect = True
)
def test_the_lock_check_skips_while_its_files_are_unchanged_and_reruns_on_a_change(
    edited      : str,
    lock_copy   : Path,
    mise        : StandIn,
    monkeypatch : MonkeyPatch
):
    """
    Asserts that a second `mise run lock:check` over an unchanged root
    skips, and a run after one file it reads changes, or with an argument a
    reader adds, runs it again.
    """
    config = lock_copy / ".mise/config.toml"
    config.write_text(config.read_text().split("[tools]")[0] + '[tools]\nuv = "1"\n')
    monkeypatch.setenv("PINS", '{"uv": [{"version": "1"}]}')
    trusted(monkeypatch, lock_copy)
    skipped = f"[lock:check] {SKIPPED}"
    (lock_copy / "uv.lock").write_text("\n", encoding="utf-8")
    for folder in (".cargo", "crate", "docs/kit"):
        (lock_copy / folder).mkdir(parents=True)
    for name in (
        ".cargo/config.toml", "Cargo.lock", "Cargo.toml",
        "crate/Cargo.toml", "crate/pyproject.toml", "docs/bun.lock",
        "docs/bunfig.toml", "docs/kit/package.json", "docs/package.json"
    ):
        (lock_copy / name).write_text("{}\n", encoding="utf-8")

    assert skipped not in mise_run(lock_copy, "lock:check")
    assert skipped in mise_run(lock_copy, "lock:check")

    with (lock_copy / edited).open("a", encoding="utf-8") as appended:
        appended.write("\n")
    assert skipped not in mise_run(lock_copy, "lock:check")
    assert skipped in mise_run(lock_copy, "lock:check")

    assert skipped not in mise_run(lock_copy, "lock:check", "--", "--marker")


def trusted(monkeypatch: MonkeyPatch, root: Path):
    """
    Trusts the copy at `root`, disables its pins, and keeps inherited
    installation settings from changing the machine's lockfiles.
    """
    config = (root / ".mise/config.toml").read_text(encoding="utf-8")
    monkeypatch.setenv("MISE_AUTO_INSTALL", "0")
    monkeypatch.setenv("MISE_DISABLE_TOOLS", ",".join(from_toml(config)["tools"]))
    monkeypatch.setenv("MISE_TRUSTED_CONFIG_PATHS", str(root))
