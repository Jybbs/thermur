"""
Pins the reports `py:coverage` writes, the status it exits with, and the
domains the workflow rows running it split the suite into.
"""

from collections.abc  import Callable
from common.stand_ins import StandIn
from pathlib          import Path
from pytest           import Config, fixture, mark, param
from shlex            import quote
from subprocess       import run
from sys              import executable
from textwrap         import dedent

from thermur.repo.checkout import Checkout


@fixture
def domains(pytestconfig: Config) -> dict[str, list[str]]:
    """
    Reads the workflow rows running `py:coverage`.

    Returns:
        The test paths each row runs, by the row's domain.
    """
    return {
        row["domain"]: row["tests"].split()
        for *_, job in Checkout(root=pytestconfig.rootpath).jobs
        for row in job.rows
        if row.get("task") == "py:coverage"
    }


@fixture
def workflow(stand_in: Callable[[str, str], StandIn], tmp_path: Path) -> Path:
    """
    Writes a workflow of two domain rows under `tmp_path`, beside a stand-in
    `uv` running its Python under the suite's interpreter, which holds
    `thermur` where `tmp_path` holds no project.

    Returns:
        The folder to run `py:coverage` from.
    """
    path = tmp_path / ".github/workflows/ci.yml"
    path.parent.mkdir(parents=True)
    path.write_text(
        dedent(
            """\
            name: CI
            on: { push: {} }
            jobs:
              check:
                runs-on: ubuntu
                strategy:
                  matrix:
                    include:
                      - { domain: first, tests: tests/py/flock tests/py/air }
                      - { domain: second, tests: tests/py/wind }
        """
        ),
        encoding = "utf-8"
    )
    stand_in("uv", f'shift 4; exec {quote(executable)} "$@"')
    return tmp_path


def test_a_domain_no_row_runs_fails_before_the_suite(
    pytestconfig : Config,
    stand_in     : Callable[[str, str], StandIn],
    workflow     : Path
):
    """
    Asserts that `py:coverage` exits 1 naming a domain that no workflow row
    runs, without running the suite or writing data under that name.
    """
    stand_in("pytest", "mkdir -p .cache/coverage")
    ran = run(
        [pytestconfig.rootpath / ".mise/tasks/py/coverage", "--domain=third"],
        capture_output = True,
        cwd            = workflow,
        text           = True
    )

    assert (ran.returncode, ran.stderr) == (
        1, "No row of .github/workflows/ci.yml runs the domain third\n"
    )
    assert not (workflow / ".cache/coverage").exists()


def test_a_domain_s_run_copies_its_data_and_leaves_the_report(
    pytestconfig : Config,
    stand_in     : Callable[[str, str], StandIn],
    workflow     : Path
):
    """
    Asserts that `py:coverage` under `--domain` hands pytest every other
    argument and then the test folders of that domain's row, exits with
    the status of the suite, copies the suite's data to the folder naming
    the domain, and reports nothing, so no domain fails on the part of the
    package another domain covers.
    """
    stand_in(
        "pytest",
        'mkdir -p .cache/coverage; echo "$*" > .cache/coverage/data; exit 1'
    )
    coverage = stand_in("coverage", "exit 0")
    ran      = run(
        [
            pytestconfig.rootpath / ".mise/tasks/py/coverage",
            "--domain=first", "--exitfirst"
        ],
        capture_output = True,
        cwd            = workflow
    )
    copied = workflow / ".cache/coverage/domains/first/data"

    assert (ran.returncode, coverage.commands, copied.read_text(encoding="utf-8")) == (
        1,
        [],
        "--cov --cov-fail-under=0 --cov-report= --exitfirst "
        "tests/py/flock tests/py/air\n"
    )


def test_an_empty_domain_fails_as_an_argument_pytest_refuses(
    pytestconfig : Config,
    stand_in     : Callable[[str, str], StandIn],
    tmp_path     : Path
):
    """
    Asserts that `py:coverage` hands `--domain=` to pytest and exits with
    the status of its refusal, rather than running the whole suite.
    """
    stand_in(
        "pytest",
        '[ "$*" != "--cov --cov-fail-under=0 --cov-report= --domain=" ] || exit 4'
    )
    stand_in("coverage", "exit 0")
    ran = run(
        [pytestconfig.rootpath / ".mise/tasks/py/coverage", "--domain="],
        capture_output = True,
        cwd            = tmp_path
    )

    assert ran.returncode == 4


def test_every_test_module_runs_in_the_row_of_one_domain(
    domains      : dict[str, list[str]],
    pytestconfig : Config,
    tracked      : list[Path]
):
    """
    Asserts that exactly one `py:coverage` row runs each test module under
    `tests/py`, so a module in a folder no row names fails here.
    """
    unrun = set(pytestconfig.getini("norecursedirs"))

    assert {
        path: held
        for path in tracked
        if path.full_match("tests/py/**/*.py")
        and path.name != "conftest.py"
        and unrun.isdisjoint(path.parts)
        and len(
            held := [
                domain
                for domain, folders in domains.items()
                if any(map(path.is_relative_to, folders))
            ]
        )
        != 1
    } == {}


def test_the_combining_row_names_every_domain(
    domains      : dict[str, list[str]],
    pytestconfig : Config
):
    """
    Asserts that the row running `py:combine` names the domain of every
    `py:coverage` row, so a domain handing over no data fails the combined
    report.
    """
    assert [
        row["domains"].split()
        for *_, job in Checkout(root=pytestconfig.rootpath).jobs
        for row in job.rows
        if row.get("task") == "py:combine"
    ] == [list(domains)]


@mark.parametrize(
    ("measured", "reported", "status"),
    [
        param(0, 0, 0, id="both-pass"),
        param(1, 0, 1, id="a-test-fails"),
        param(0, 2, 2, id="below-fail-under"),
        param(1, 2, 2, id="both-fail")
    ]
)
def test_the_coverage_reports_whatever_the_suite_returns(
    measured     : int,
    pytestconfig : Config,
    reported     : int,
    stand_in     : Callable[[str, str], StandIn],
    status       : int
):
    """
    Asserts that `py:coverage` writes the HTML report at any total and
    runs the terminal report, which fails below `fail_under`, whether or
    not a test failed, exiting with the report's status where it fails and
    otherwise with the status of the suite.
    """
    stand_in("pytest", f"exit {measured}")
    coverage = stand_in(
        "coverage",
        f'[ "$*" = "html --fail-under=0" ] || exit {reported}'
    )
    ran = run(
        [pytestconfig.rootpath / ".mise/tasks/py/coverage"],
        capture_output = True,
        cwd            = pytestconfig.rootpath
    )

    assert (ran.returncode, coverage.commands) == (
        status,
        ["coverage html --fail-under=0", "coverage report"]
    )
