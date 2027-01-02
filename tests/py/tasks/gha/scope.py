"""
Pins which side of `🐦‍⬛ CI` `gha:scope` chooses for the files a pull
request changes, the listing it asks GitHub for, and where it writes the
choice.
"""

from collections.abc  import Callable
from common.stand_ins import StandIn
from pathlib          import Path
from pytest           import (
    CaptureFixture, Config, MonkeyPatch, fixture, mark, param, raises
)
from subprocess import CalledProcessError, run
from sys        import executable
from types      import ModuleType

from thermur.repo.checkout import Checkout
from thermur.repo.checks   import PagesCheck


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
        param(
            ("docs/.vitepress/config/.oxlintrc.json",),
            False,
            True,
            id = "site-dotfile"
        ),
        param(("tests/site/lib/math.test.ts",), False, True, id="site-tests"),
        param(("tests/kit/motion/gate.test.ts",), False, True, id="kit-tests"),
        param(
            ("docs/.vitepress/lib/measured/still-air.json",),
            True,
            True,
            id = "measured"
        ),
        param(("docs/.vitepress/lib/rendered/a.md",), True, True, id="rendered"),
        param(
            ("docs/.vitepress/config.toml",),
            True,
            True,
            id = "toml-under-excluded"
        ),
        param(("pyproject.toml",), True, True, id="manifest"),
        param((".github/CONTRIBUTING.md",), True, True, id="contributing"),
        param((".github/README.md",), True, True, id="readme"),
        param((".gitignore",), True, True, id="gitignore"),
        param(("hk.pkl",), True, True, id="hk"),
        param((".github/workflows/ci.yml",), True, True, id="workflow"),
        param((".mise/tasks/gha/scope.py",), True, True, id="scope-task"),
        param((".github/PULL_REQUEST_TEMPLATE.md",), True, True, id="template"),
        param((".github/labels.toml",), True, True, id="labels"),
        param((".mise/tasks/repo/release",), True, True, id="release-task"),
        param((".github/scripts/release-project.ts",), True, True, id="scripts"),
        param((".mise/lib/suites.sh",), True, True, id="suites-library"),
        param(("tests/scripts/release.test.ts",), True, True, id="scripts-tests"),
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
        "'repos/Jybbs/thermur/pulls/55/files?per_page=100'"
    ]


def test_every_file_the_site_build_reads_runs_the_site_checks(
    pytestconfig : Config,
    scope        : type
):
    """
    Asserts that every tracked file `pages.yml` builds the site from runs
    the site checks in `gha:scope`.
    """
    missed = [
        file.as_posix()
        for file in Checkout(root=pytestconfig.rootpath).tracked(*PagesCheck.reads)
        if not scope((file.as_posix(),)).runs("site")
    ]

    assert missed == []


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


def test_the_choice_prints_where_no_runner_collects_it(
    capsys : CaptureFixture[str],
    scope  : type
):
    """
    Asserts that the choice prints to stdout where `GITHUB_OUTPUT` is unset,
    as on a laptop.
    """
    scope(("src/thermur/repo/checks.py",)).write()

    assert capsys.readouterr().out.splitlines() == ["package=true", "site=false"]


def test_the_task_runs_as_its_own_process(
    monkeypatch  : MonkeyPatch,
    pytestconfig : Config,
    stand_in     : Callable[[str, str], StandIn]
):
    """
    Asserts that running the task script directly prints both choices and
    exits cleanly with nothing on stderr.
    """
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    monkeypatch.setenv("GITHUB_REPOSITORY", "Jybbs/thermur")
    monkeypatch.setenv("PULL", "55")
    stand_in("gh", 'printf "docs/.vitepress/theme/index.ts\\n"\n')

    task = run(
        [executable, pytestconfig.rootpath / ".mise/tasks/gha/scope.py"],
        capture_output = True,
        text           = True
    )

    assert (task.returncode, task.stdout.splitlines(), task.stderr) == (
        0,
        ["package=false", "site=true"],
        ""
    )
