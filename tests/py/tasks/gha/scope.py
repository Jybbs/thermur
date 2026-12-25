"""
Pins which side of `🐦‍⬛ CI` `gha:scope` chooses for the files a pull
request changes, the listing it asks GitHub for, and where it writes the
choice.
"""

from collections.abc  import Callable
from common.stand_ins import StandIn
from pathlib          import Path
from pytest           import CaptureFixture, MonkeyPatch, fixture, mark, param, raises
from subprocess       import CalledProcessError
from types            import ModuleType


@fixture
def scope(load_task: Callable[[str], ModuleType], monkeypatch: MonkeyPatch) -> type:
    """
    Loads the task's record with no pull request numbered and no output file
    set, in the repository the runner names.
    """
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    monkeypatch.delenv("PULL", raising=False)
    monkeypatch.setenv("GITHUB_REPOSITORY", "Jybbs/thermur")
    return load_task(".mise/tasks/gha/scope.py").Scope


@mark.parametrize(
    ("files", "package", "site"),
    [
        param(("src/thermur/repo/checks.py",), True, False, id="package"),
        param(("docs/.vitepress/theme/index.ts",), False, True, id="site-code"),
        param(("tests/site/lib/math.test.ts",), False, True, id="site-tests"),
        param(("tests/kit/motion/gate.test.ts",), False, True, id="kit-tests"),
        param(("docs/.vitepress/lib/rendered/a.md",), True, True, id="rendered"),
        param(("docs/package.toml",), True, True, id="manifest-under-docs"),
        param(("pyproject.toml",), True, True, id="manifest"),
        param((".github/workflows/ci.yml",), True, True, id="workflow"),
        param(("docs/index.md",), True, True, id="page"),
        param(
            ("src/thermur/repo/checks.py", "tests/site/lib/math.test.ts"),
            True,
            True,
            id = "both"
        ),
        param((), False, False, id="nothing"),
        param(None, True, True, id="no-pull-request")
    ]
)
def test_each_side_runs_where_a_changed_file_passes_its_filter(
    files   : tuple[str, ...] | None,
    package : bool,
    scope   : type,
    site    : bool
):
    """
    Asserts that a side runs where any changed file passes its filter, a
    later glob overriding an earlier `!` glob, and that both run where no
    pull request started the run.
    """
    chosen = scope(files)

    assert (chosen.runs("package"), chosen.runs("site")) == (package, site)


def test_a_failed_listing_raises(
    monkeypatch : MonkeyPatch,
    scope       : type,
    stand_in    : Callable[[str, str], StandIn]
):
    """
    Asserts that the task fails where `gh` does, so the `📡 Readout` gate
    reads a failed choice.
    """
    monkeypatch.setenv("PULL", "55")
    stand_in("gh", "exit 1\n")

    with raises(CalledProcessError):
        scope.running()


@mark.parametrize("pull", [None, ""], ids=["unset", "empty"])
def test_a_run_no_pull_request_started_lists_nothing(
    monkeypatch : MonkeyPatch,
    pull        : str | None,
    scope       : type
):
    """
    Asserts that a dispatched run, whose `PULL` is empty or unset, asks
    GitHub for nothing.
    """
    if pull is not None:
        monkeypatch.setenv("PULL", pull)

    assert scope.running().files is None


def test_a_pull_request_s_files_are_listed_under_both_names(
    monkeypatch : MonkeyPatch,
    scope       : type,
    stand_in    : Callable[[str, str], StandIn]
):
    """
    Asserts that the task reads every page of the pull request's files, a
    renamed file under the name it takes and the one it leaves.
    """
    monkeypatch.setenv("PULL", "55")
    gh = stand_in("gh", 'printf "tests/site/new.ts\\nsrc/thermur/old.py\\n"\n')

    assert scope.running().files == ("tests/site/new.ts", "src/thermur/old.py")
    assert gh.commands == [
        "gh api --jq '.[] | .filename, .previous_filename // empty' --paginate "
        "repos/Jybbs/thermur/pulls/55/files"
    ]


def test_the_choice_appends_to_the_runner_s_output_file(
    capsys      : CaptureFixture[str],
    monkeypatch : MonkeyPatch,
    scope       : type,
    tmp_path    : Path
):
    """
    Asserts that the choice is appended to the file `GITHUB_OUTPUT` names,
    after whatever it already holds, and printed nowhere.
    """
    page = tmp_path / "output"
    page.write_text("earlier=1\n")
    monkeypatch.setenv("GITHUB_OUTPUT", str(page))

    scope(("tests/site/lib/math.test.ts",)).write()

    assert page.read_text() == "earlier=1\npackage=false\nsite=true\n"
    assert capsys.readouterr().out == ""
