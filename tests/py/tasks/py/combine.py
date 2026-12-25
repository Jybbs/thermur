"""
Pins the status `py:combine` exits with over the data each domain wrote, and
the one entry for each source file in the data combined from every domain.
"""

from collections.abc  import Callable
from common.stand_ins import StandIn
from coverage         import Coverage, CoverageData
from pathlib          import Path
from pytest           import Config, mark, param
from shutil           import copy
from subprocess       import run
from sys              import executable

LINES = 20


@mark.parametrize(
    ("domains", "named", "status"),
    [
        param(
            {"first": range(1, 11), "second": range(11, 21)},
            ["first", "second"],
            0,
            id = "both"
        ),
        param(
            {"first": range(1, 11), "second": range(11, 19)},
            ["first", "second"],
            2,
            id = "below-fail-under"
        ),
        param(
            {"first": range(1, 21)},
            ["first", "second"],
            1,
            id = "the-second-missing"
        ),
        param(
            {"second": range(1, 21)},
            ["first", "second"],
            1,
            id = "the-first-missing"
        ),
        param(
            {"first": range(1, 21), "second": b""},
            ["first", "second"],
            1,
            id = "one-empty"
        ),
        param(
            {"first": range(1, 21), "second": b"cut"},
            ["first", "second"],
            1,
            id = "one-unreadable"
        ),
        param({"first": range(1, 21)}, [], 1, id="no-domain-named")
    ]
)
def test_the_combined_report_takes_the_data_of_every_domain_named(
    domains      : dict[str, range | bytes],
    named        : list[str],
    pytestconfig : Config,
    stand_in     : Callable[[str, str], StandIn],
    status       : int,
    tmp_path     : Path
):
    """
    Asserts that `py:combine` passes where the data of the domains it names
    together reaches `fail_under`, fails where the total falls short, fails
    where it names no domain, and fails where a domain's data is missing or
    unreadable, even where another domain alone covers every line, that data
    an earlier run left in the data file adds nothing to the total, and that
    a second run reads the same data to the same status.
    """
    stand_in("coverage", f'exec "{executable}" -m coverage "$@"')
    copy(pytestconfig.rootpath / "pyproject.toml", tmp_path)
    source = tmp_path / "src/thermur/flock.py"
    source.parent.mkdir(parents=True)
    source.write_text("flown = True\n" * LINES, encoding="utf-8")
    written = {
        f".cache/coverage/domains/{position}/{name}/data": held
        for position, (name, held) in enumerate(domains.items())
    } | {".cache/coverage/data": range(1, LINES + 1)}

    for path, held in written.items():
        data = tmp_path / path
        data.parent.mkdir(exist_ok=True, parents=True)
        if isinstance(held, bytes):
            data.write_bytes(held)
            continue
        walked   = [-1, *held, -1]
        measured = CoverageData(basename=data)
        measured.add_arcs(
            {"src/thermur/flock.py": list(zip(walked, walked[1:], strict=False))}
        )
        measured.write()

    ran = [
        run(
            [pytestconfig.rootpath / ".mise/tasks/py/combine", *named],
            capture_output = True,
            cwd            = tmp_path
        )
        for _ in range(2)
    ]

    assert [done.returncode for done in ran] == [status, status], ran[-1].stderr


def test_the_domains_combine_into_one_entry_for_each_source_file(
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
