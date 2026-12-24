"""
Pins the status `py:combine` exits with over the data the shares wrote.
"""

from collections.abc  import Callable
from common.stand_ins import StandIn
from coverage         import CoverageData
from pathlib          import Path
from pytest           import Config, mark, param
from shutil           import copy
from subprocess       import run
from sys              import executable

LINES = 20


@mark.parametrize(
    ("shares", "status"),
    [
        param({"1-of-2": range(1, 11), "2-of-2": range(11, 21)}, 0, id="both"),
        param(
            {"1-of-2": range(1, 11), "2-of-2": range(11, 19)},
            2,
            id = "below-fail-under"
        ),
        param({"1-of-2": range(1, 21)}, 1, id="the-second-missing"),
        param({"2-of-2": range(1, 21)}, 1, id="the-first-missing"),
        param({"1-of-2": range(1, 21), "2-of-2": b""}, 1, id="one-empty"),
        param({"1-of-2": range(1, 21), "2-of-2": b"cut"}, 1, id="one-unreadable"),
        param(
            {"1-of-2": range(1, 21), "2-of-2": range(1, 21), "3-of-3": range(1, 21)},
            1,
            id = "two-splits"
        ),
        param({}, 1, id="no-share")
    ]
)
def test_the_combined_report_takes_the_data_of_every_share(
    pytestconfig : Config,
    shares       : dict[str, range | bytes],
    stand_in     : Callable[[str, str], StandIn],
    status       : int,
    tmp_path     : Path
):
    """
    Asserts that `py:combine` passes where every share's data together
    reaches `fail_under`, fails where the total falls short, and fails where
    a share's data is missing or unreadable, even where another share alone
    covers every line, that data an earlier run left in the data file adds
    nothing to the total, and that a second run reads the same data to the
    same status.
    """
    stand_in("coverage", f'exec "{executable}" -m coverage "$@"')
    copy(pytestconfig.rootpath / "pyproject.toml", tmp_path)
    source = tmp_path / "src/thermur/flock.py"
    source.parent.mkdir(parents=True)
    source.write_text("flown = True\n" * LINES, encoding="utf-8")
    written = {
        f".cache/coverage/shares/{position}/{name}/data": held
        for position, (name, held) in enumerate(shares.items())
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
            [pytestconfig.rootpath / ".mise/tasks/py/combine"],
            capture_output = True,
            cwd            = tmp_path
        )
        for _ in range(2)
    ]

    assert [done.returncode for done in ran] == [status, status], ran[-1].stderr
