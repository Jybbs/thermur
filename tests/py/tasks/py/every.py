"""
Pins the arguments each `py` task hands the formatter, `uv`, `mise`, or
pytest, meaning the folders the formatter reads, every argument a reader
adds, the annotations and `--only-dev` run `py:check` uses under GitHub
Actions, and the offline `mise lock --check` it runs outside GitHub Actions.
"""

from collections.abc  import Callable
from common.stand_ins import StandIn
from pathlib          import Path
from pytest           import Config, MonkeyPatch, mark, param
from re               import sub
from shlex            import quote
from subprocess       import run

FOLDERS = [".mise/lib", ".mise/tasks", "src", "tests"]


@mark.parametrize(
    ("task", "actions", "passed"),
    [
        param(
            "check",
            "true",
            [
                "run", "--exact", "--locked", "--only-dev", "prose",
                "check", "--output-format", "github", "--marker",
                *FOLDERS
            ],
            id = "check-actions"
        ),
        param(
            "check",
            "",
            ["check", "--output-format", "text", "--marker", *FOLDERS],
            id = "check-empty"
        ),
        param(
            "check",
            None,
            ["check", "--output-format", "text", "--marker", *FOLDERS],
            id = "check-unset"
        ),
        param("format", None, ["format", "--marker", *FOLDERS], id="format"),
        param("test", None, ["--marker"], id="test"),
        param(
            "coverage",
            None,
            [
                "--cov", "--cov-fail-under=0", "--cov-report=", "--marker",
                "html", "--fail-under=0", "report"
            ],
            id = "coverage"
        )
    ]
)
def test_each_task_hands_its_program_every_argument(
    actions      : str | None,
    monkeypatch  : MonkeyPatch,
    passed       : list[str],
    pytestconfig : Config,
    stand_in     : Callable[[str, str], StandIn],
    task         : str,
    tmp_path     : Path
):
    """
    Asserts that each `py` task runs its program on the arguments it fixes
    followed by every argument a reader adds, with `py:check` running `uv
    run --exact --locked --only-dev prose check --output-format github` and
    skipping `mise lock --check` where `GITHUB_ACTIONS` is set, and running
    `mise lock --check --json` under `MISE_LOCKED_SCOPES=project` beside
    `prose check --output-format text` where it is empty or unset.
    """
    root = pytestconfig.rootpath
    for program in ("coverage", "prose", "pytest", "uv"):
        stand_in(program, 'printf "%s\\n" "$@"')
    scopes = tmp_path / "scopes"
    mise   = stand_in(
        "mise",
        f'printf "%s" "$MISE_LOCKED_SCOPES" > {quote(str(scopes))}\nexit 0'
    )

    if actions is not None:
        monkeypatch.setenv("GITHUB_ACTIONS", actions)

    printed = run(
        [root / ".mise/tasks/py" / task, "--marker"],
        capture_output = True,
        check          = True,
        cwd            = root,
        text           = True
    ).stdout.splitlines()

    assert printed == passed
    if task == "check":
        if actions:
            assert mise.commands == []
            assert not scopes.exists()
        else:
            assert mise.commands == ["mise lock --check --json"]
            assert scopes.read_text() == "project"


def test_check_exits_with_prose_status_when_lockfile_is_current(
    mise         : StandIn,
    pytestconfig : Config,
    stand_in     : Callable[[str, str], StandIn],
    tmp_path     : Path
):
    """
    Asserts that `py:check` outside GitHub Actions exits with the non-zero
    status `prose` returns when `mise lock --check` passes.
    """
    prose = stand_in("prose", 'echo "format finding" >&2\nexit 2')

    result = run(
        [pytestconfig.rootpath / ".mise/tasks/py/check"],
        capture_output = True,
        cwd            = tmp_path,
        text           = True
    )

    assert result.returncode == 2
    assert "format finding" in result.stderr
    assert mise.commands == ["mise lock --check --json"]
    assert prose.commands == [f"prose check --output-format text {' '.join(FOLDERS)}"]


def test_check_fails_offline_on_a_moved_pin_outside_github_actions(
    lock_copy    : Path,
    monkeypatch  : MonkeyPatch,
    pytestconfig : Config,
    stand_in     : Callable[[str, str], StandIn]
):
    """
    Asserts that moving a pin in `.mise/config.toml` without relocking
    fails `py:check` through the real `mise lock --check` outside GitHub
    Actions, while under GitHub Actions `py:check` leaves lockfile checking
    to `lock:check`.
    """
    config = lock_copy / ".mise/config.toml"
    config.write_text(
        sub(r'(?m)^(zizmor\s*=\s*)".+"$', r'\1"0.0.1"', config.read_text())
    )
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("MISE_HTTP_RETRIES", "0")
    monkeypatch.setenv("MISE_TRUSTED_CONFIG_PATHS", str(lock_copy))
    stand_in("prose", "exit 0")
    stand_in("uv", "exit 0")

    local = run(
        [pytestconfig.rootpath / ".mise/tasks/py/check"],
        capture_output = True,
        cwd            = lock_copy,
        text           = True
    )
    assert local.returncode == 1
    assert "zizmor@0.0.1 is not in the lockfile" in local.stderr

    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    ci = run(
        [pytestconfig.rootpath / ".mise/tasks/py/check"],
        capture_output = True,
        cwd            = lock_copy,
        text           = True
    )
    assert ci.returncode == 0


def test_check_reports_a_stale_mise_lockfile_outside_github_actions(
    monkeypatch  : MonkeyPatch,
    pytestconfig : Config,
    stand_in     : Callable[[str, str], StandIn],
    tmp_path     : Path
):
    """
    Asserts that `py:check` outside GitHub Actions fails when `mise lock
    --check` reports a stale lockfile, prints what `mise` reported on
    stderr, sets `MISE_LOCKED_SCOPES=project`, and still runs `prose`.
    """
    monkeypatch.setenv("MISE_LOCKED_SCOPES", "global")
    mise = stand_in(
        "mise",
        'printf "%s" "$MISE_LOCKED_SCOPES" > scopes\n'
        'echo "gh@0.0.1 is not in the lockfile" >&2\nexit 1'
    )
    stand_in("prose", 'printf "%s\\n" "$@" > prose.args')

    result = run(
        [pytestconfig.rootpath / ".mise/tasks/py/check"],
        capture_output = True,
        cwd            = tmp_path,
        text           = True
    )

    assert result.returncode == 1
    assert "gh@0.0.1 is not in the lockfile" in result.stderr
    assert (tmp_path / "scopes").read_text() == "project"
    assert mise.commands == ["mise lock --check --json"]
    assert (tmp_path / "prose.args").read_text().splitlines() == [
        "check", "--output-format", "text",
        *FOLDERS
    ]


@mark.parametrize("flag", ["--collect-only", "--co"])
def test_test_runs_on_no_workers_where_it_only_collects(
    flag         : str,
    pytestconfig : Config,
    stand_in     : Callable[[str, str], StandIn]
):
    """
    Asserts that `py:test` puts `--numprocesses=0` before every argument a
    reader passes with `--collect-only` or `--co`, which leaves syrupy no
    worker reports to expect.
    """
    root = pytestconfig.rootpath
    stand_in("pytest", 'printf "%s\\n" "$@"')

    printed = run(
        [root / ".mise/tasks/py/test", "-q", flag],
        capture_output = True,
        check          = True,
        cwd            = root,
        text           = True
    ).stdout.splitlines()

    assert printed == ["--numprocesses=0", "-q", flag]
