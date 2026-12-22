"""
Pins the `--share` option `common.shares` adds, which splits the suite by
test across several machines, meaning the tests each share runs under any
`pytest-randomly` seed, the unused snapshot every share reports, and the one
entry for each source file in the coverage data combined from every share.
"""

from common.children import nested
from common.shares   import share
from coverage        import Coverage, CoverageData
from os              import pathsep
from pathlib         import Path
from pytest          import (
    Config, MonkeyPatch, TempPathFactory, fixture, mark, param, raises
)
from re         import findall
from subprocess import CompletedProcess, run
from sys        import executable

CASES = [f"test_{number}" for number in range(5)]


def dealt(
    folder           : Path,
    source           : str,
    tmp_path_factory : TempPathFactory
) -> list[set[str]]:
    """
    Writes `source` as one test module under `folder` and runs each of two
    shares of it.

    Returns:
        The names of the tests each share passed, in share order.
    """
    (folder / "test_dealt.py").write_text(
        f"from pytest import mark\n\n{source}",
        encoding = "utf-8"
    )
    return [
        set(
            findall(
                r"::(\w+) PASSED",
                ran(folder, tmp_path_factory, f"--share={index}/2", check=True).stdout
            )
        )
        for index in (1, 2)
    ]


@fixture
def sharing(
    monkeypatch  : MonkeyPatch,
    pytestconfig : Config,
    tmp_path     : Path
) -> Path:
    """
    Writes a conftest under `tmp_path` registering `common.shares` as
    a plugin, so a run of pytest there takes `--share`. It clears the
    variable naming the pytest-xdist worker running this case, under which
    syrupy reads that run as a worker and leaves its unused snapshots to a
    controller that never runs.

    Returns:
        The folder holding the conftest.
    """
    root = pytestconfig.rootpath
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)
    monkeypatch.setenv("PYTHONPATH", pathsep.join(map(str, [root, root / "tests/py"])))
    (tmp_path / "conftest.py").write_text(
        'pytest_plugins = ["common.shares"]\n',
        encoding = "utf-8"
    )
    return tmp_path


@fixture
def suite(sharing: Path, tmp_path_factory: TempPathFactory) -> Path:
    """
    Writes one module of the cases `CASES` names under the folder `sharing`
    holds, and records the snapshot each case matches.

    Returns:
        The path of the module holding the cases.
    """
    module = sharing / "test_cases.py"
    written(CASES, module)
    ran(sharing, tmp_path_factory, "--snapshot-update", check=True)
    return module


def ran(
    folder           : Path,
    tmp_path_factory : TempPathFactory,
    *options         : str,
    check            : bool = False
) -> CompletedProcess[str]:
    """
    Runs pytest over `folder` on one process with `options` through
    `nested`, listing each test's outcome.

    Returns:
        The finished run, its output captured.
    """
    return nested(
        [
            executable, "-m", "pytest", "--numprocesses=0",
            "-p", "no:cacheprovider", "-v",
            *options,
            folder
        ],
        tmp_path_factory,
        check = check
    )


@mark.parametrize(
    "seeds",
    [param((1, 1), id="one-seed"), param((1, 2), id="two-seeds")]
)
def test_the_shares_run_every_test_once_under_any_seed(
    seeds            : tuple[int, int],
    suite            : Path,
    tmp_path_factory : TempPathFactory
):
    """
    Asserts that the two shares of the suite pass every case between them,
    each case in one share alone, whether each share runs under the same
    `pytest-randomly` seed or under its own.
    """
    passed = [
        {
            case
            for case in CASES
            if f"test_cases.py::{case} PASSED" in ran(
                suite.parent,
                tmp_path_factory,
                f"--randomly-seed={seed}",
                f"--share={index}/2"
            ).stdout
        }
        for index, seed in enumerate(seeds, start=1)
    ]

    assert (passed[0] | passed[1], passed[0] & passed[1]) == (set(CASES), set())


@mark.parametrize(
    ("kept", "status"),
    [
        param(CASES, 0, id="every-snapshot-read"),
        param(CASES[1:], 1, id="one-snapshot-unread")
    ]
)
@mark.parametrize("index", [1, 2])
def test_every_share_reports_a_snapshot_no_test_reads(
    index            : int,
    kept             : list[str],
    status           : int,
    suite            : Path,
    tmp_path_factory : TempPathFactory
):
    """
    Asserts that each share fails on a snapshot whose case the module
    no longer holds, and passes where every snapshot belongs to a case,
    including the snapshots of the cases another share runs.
    """
    written(kept, suite)

    assert ran(
        suite.parent,
        tmp_path_factory,
        f"--share={index}/2"
    ).returncode == status


def test_the_shares_combine_into_one_entry_for_each_source_file(
    pytestconfig : Config,
    tmp_path     : Path
):
    """
    Asserts that coverage data measured in two checkouts at different paths
    under the `pyproject.toml` coverage settings combines into one entry for
    a source file both measured, which their relative paths make possible.
    """
    manifest  = pytestconfig.rootpath / "pyproject.toml"
    data_file = Coverage(config_file=manifest).config.data_file
    settings  = f"--rcfile={manifest}"
    checkouts = [tmp_path / name for name in ("one", "two")]
    for checkout in checkouts:
        (checkout / "src/thermur").mkdir(parents=True)
        (checkout / "src/thermur/flock.py").write_text(
            "flown = True\n",
            encoding = "utf-8"
        )
        run(
            [executable, "-m", "coverage", "run", settings, "src/thermur/flock.py"],
            capture_output = True,
            check          = True,
            cwd            = checkout
        )
    run(
        [
            executable, "-m", "coverage", "combine", settings,
            *(str(checkout / data_file) for checkout in checkouts)
        ],
        capture_output = True,
        check          = True,
        cwd            = tmp_path
    )
    combined = CoverageData(basename=tmp_path / data_file)
    combined.read()

    assert sorted(combined.measured_files()) == ["src/thermur/flock.py"]


@mark.parametrize(
    "names",
    [
        param(("a", "c", "b", "d"), id="heaviest-two-apart-by-name"),
        param(("b", "a", "c", "d"), id="heaviest-two-adjacent-by-name"),
        param(("d", "a", "b", "c"), id="heaviest-last-by-name")
    ]
)
def test_the_two_heaviest_tests_run_in_different_shares_under_any_name(
    names            : tuple[str, ...],
    sharing          : Path,
    tmp_path_factory : TempPathFactory
):
    """
    Asserts that the two tests carrying the largest `slow` weights run in
    different shares whatever names they and the lighter tests carry.
    """
    weighted = dict(zip(names, (300, 200, 100, 1), strict=True))
    heaviest = {f"test_{name}" for name in names[:2]}
    passed   = dealt(
        folder = sharing,
        source = "".join(
            f"@mark.slow({weight})\ndef test_{name}():\n    pass\n\n"
            for name, weight in weighted.items()
        ),
        tmp_path_factory = tmp_path_factory
    )

    assert [len(share & heaviest) for share in passed] == [1, 1]


def test_the_tests_of_one_group_run_in_one_share(
    sharing          : Path,
    tmp_path_factory : TempPathFactory
):
    """
    Asserts that the tests sharing an `xdist_group` run in one share
    together, so the module fixture they share is built in that share alone.
    """
    grouped = {f"test_grouped_{index}" for index in range(3)}
    passed  = dealt(
        folder = sharing,
        source = "".join(
            f"@mark.xdist_group('flight')\ndef {name}():\n    pass\n\n"
            for name in sorted(grouped)
        )
        + "def test_alone():\n    pass\n\n",
        tmp_path_factory = tmp_path_factory
    )

    assert passed == [grouped, {"test_alone"}]


@mark.parametrize("text", ["0/2", "3/2", "1", "one/two"])
def test_a_share_outside_its_count_is_refused(text: str):
    """
    Asserts that `share` refuses an index outside 1 to the count and text
    holding no pair of whole numbers.
    """
    with raises(ValueError):
        share(text)


def written(cases: list[str], module: Path):
    """
    Writes into `module` one case for each name in `cases`, each matching a
    snapshot of its own name.
    """
    module.write_text(
        "".join(
            f"def {case}(snapshot):\n    assert snapshot == {case!r}\n\n"
            for case in cases
        ),
        encoding = "utf-8"
    )
