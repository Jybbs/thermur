"""
Pins what `repo:bump` moves for each flag it takes, meaning the release
`uv version --bump` writes into `[project].version`, the `thermur` entry of
`uv.lock` and the `version` of `CITATION.cff` the task writes before it, and
the status it exits with where two of a version and the flags are given, or
the version is no release above the current one.
"""

from collections.abc  import Callable
from common.stand_ins import StandIn
from pathlib          import Path
from pytest           import (
    CaptureFixture, Config, MonkeyPatch, fixture, mark, param, raises
)
from re         import sub
from subprocess import run
from types      import ModuleType

from thermur.repo.checkout import Checkout

LOCK = """
[[package]]
name = "filelock"
version = "0.1.0"

[[package]]
name = "thermur"
version = "{version}"
"""


@fixture
def bump(
    load_task    : Callable[[str], ModuleType],
    monkeypatch  : MonkeyPatch,
    pytestconfig : Config,
    tmp_path     : Path,
    uv           : StandIn
) -> ModuleType:
    """
    Enters a folder holding the worktree's `pyproject.toml` at `0.1.0`, a
    `CITATION.cff` and a `uv.lock` naming `thermur` and one other package at
    that release, behind the stand-in `uv`.

    Returns:
        The task script, imported as a module.
    """
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pyproject.toml").write_text(
        sub(
            r'(?m)^(version\s*=\s*)".*"',
            r'\1"0.1.0"',
            (pytestconfig.rootpath / "pyproject.toml").read_text(),
            count = 1
        )
    )
    (tmp_path / "uv.lock").write_text(LOCK.format(version="0.1.0"))
    (tmp_path / "CITATION.cff").write_text(
        "cff-version: 1.2.0\ndate-released: 2026-10-02\nversion: 0.1.0\n"
    )
    return load_task(".mise/tasks/repo/bump.py")


@fixture
def uv(stand_in: Callable[[str, str], StandIn]) -> StandIn:
    """
    Puts a stand-in `uv` on the path that prints the release `0.1.0` moves
    to under the part its `--bump` names.
    """
    return stand_in(
        "uv",
        'case "$3" in\n'
        "  major) echo 1.0.0 ;;\n"
        "  minor) echo 0.2.0 ;;\n"
        "  patch) echo 0.1.1 ;;\n"
        '  --frozen) echo "$2" ;;\n'
        "esac"
    )


@mark.parametrize(
    ("flags", "target", "version"),
    [
        param({}, "--bump minor", "0.2.0", id="minor"),
        param(
            {"major": "false", "patch": "false"},
            "--bump minor",
            "0.2.0",
            id = "minor-unset"
        ),
        param({"patch": "true"}, "--bump patch", "0.1.1", id="patch"),
        param({"major": "true"}, "--bump major", "1.0.0", id="major"),
        param({"version": "0.1.1"}, "0.1.1", "0.1.1", id="exact")
    ]
)
def test_the_bump_moves_each_file_to_the_release_its_flag_names(
    bump        : ModuleType,
    capsys      : CaptureFixture[str],
    flags       : dict[str, str],
    monkeypatch : MonkeyPatch,
    target      : str,
    tmp_path    : Path,
    uv          : StandIn,
    version     : str
):
    """
    Asserts that the bump asks `uv version` for the next minor release by
    default or where mise passes each flag as `false`, or the patch or major
    one its flag names, writing the manifest through uv without a relock,
    and writes the release uv prints into the `thermur` entry of `uv.lock`
    and the `version` of `CITATION.cff`, leaving every other pin and key as
    it was.
    """
    for flag, given in flags.items():
        monkeypatch.setenv(f"usage_{flag}", given)

    bump.main()

    assert uv.commands == [
        f"uv version {target} --frozen --short --dry-run",
        f"uv version {target} --frozen --short"
    ]
    assert (tmp_path / "uv.lock").read_text() == LOCK.format(version=version)
    assert (tmp_path / "CITATION.cff").read_text() == (
        f"cff-version: 1.2.0\ndate-released: 2026-10-02\nversion: {version}\n"
    )
    assert capsys.readouterr().out == f"{version}\n"


def test_a_citation_at_another_release_fails_before_the_lock_moves(
    bump     : ModuleType,
    tmp_path : Path,
    uv       : StandIn
):
    """
    Asserts that a `CITATION.cff` naming a release other than the manifest's
    fails the bump on that file before `uv` writes the manifest, leaving the
    `thermur` entry of `uv.lock` where it stood.
    """
    (tmp_path / "CITATION.cff").write_text("version: 0.0.9\n")

    with raises(ValueError, match="`CITATION.cff` names no `0.1.0`"):
        bump.main()

    assert (tmp_path / "uv.lock").read_text() == LOCK.format(version="0.1.0")
    assert uv.commands == ["uv version --bump minor --frozen --short --dry-run"]


def test_an_exact_version_moves_a_clone_to_it_through_uv(
    capsys       : CaptureFixture[str],
    load_task    : Callable[[str], ModuleType],
    monkeypatch  : MonkeyPatch,
    pytestconfig : Config,
    tmp_path     : Path
):
    """
    Asserts that the bump given a version moves a scratch clone to exactly
    that one through the real `uv`, in `pyproject.toml`, `uv.lock`, and
    `CITATION.cff`, leaving a lockfile uv accepts as current and no other
    tracked file changed.
    """
    clone = tmp_path / "clone"
    run(["git", "clone", "--quiet", pytestconfig.rootpath, clone], check=True)
    monkeypatch.chdir(clone)
    monkeypatch.setenv("usage_version", "97.8.9")

    load_task(".mise/tasks/repo/bump.py").main()

    checkout = Checkout(root=clone)
    assert capsys.readouterr().out == "97.8.9\n"
    assert checkout.manifest.version == "97.8.9"
    assert 'name = "thermur"\nversion = "97.8.9"\n' in (clone / "uv.lock").read_text()
    assert "\nversion: 97.8.9\n" in (clone / "CITATION.cff").read_text()
    assert checkout.run("git", "diff", "--name-only", capture=True).stdout.split() == [
        "CITATION.cff", "pyproject.toml", "uv.lock"
    ]
    checkout.run("uv", "lock", "--check", "--offline", capture=True)


@mark.parametrize(
    "given",
    [
        param({"major": "true", "patch": "true"}, id="both-flags"),
        param({"patch": "true", "version": "0.3.0"}, id="version-and-patch"),
        param({"major": "true", "version": "0.3.0"}, id="version-and-major"),
        param({"version": "0.0.9"}, id="lower"),
        param({"version": "0.1.0"}, id="equal"),
        param({"version": "0.3"}, id="short"),
        param({"version": "v0.3.0"}, id="prefixed"),
        param({"version": "0.3.0rc1"}, id="pre-release"),
        param({"version": "junk"}, id="no-version")
    ]
)
def test_a_release_the_task_cannot_move_to_exits_before_uv_runs(
    bump        : ModuleType,
    given       : dict[str, str],
    monkeypatch : MonkeyPatch,
    uv          : StandIn
):
    """
    Asserts that two of a version, `--patch`, and `--major`, or a version
    that is no `X.Y.Z` release above the current one, exit with status `2`
    before `uv` runs.
    """
    for name, value in given.items():
        monkeypatch.setenv(f"usage_{name}", value)

    with raises(SystemExit) as exited:
        bump.main()

    assert (exited.value.code, uv.commands) == (2, [])
