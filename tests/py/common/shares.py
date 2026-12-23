"""
Holds the `--share` option, which runs one share of the suite split by test
across several machines, through the hooks adding the option and skipping
every test outside the share it names. The `-p` option in `addopts` loads
this module as a plugin, and `tests/py/shares.py` checks it.
"""

from common.scheduling import group_name, slow_weight
from pytest            import Config, Item, Parser, mark


def pytest_addoption(parser: Parser):
    """
    Adds `--share`, which takes `<index>/<count>` and runs the share of the
    suite at `index`, counting from 1, out of `count` shares.
    """
    parser.addoption(
        "--share",
        help    = "Run the share at <index>, counting from 1, out of <count> shares",
        metavar = "<index>/<count>",
        type    = share
    )


def pytest_collection_modifyitems(config: Config, items: list[Item]):
    """
    Skips every test outside the share `--share` names. The tests of one
    `xdist_group` form one unit and every other test is a unit of its own.
    The units are ranked by descending `slow` weight and then by name,
    and dealt to the shares from the first to the last and back again, so
    the two heaviest land in different shares and every machine computes
    the same split under any `pytest-randomly` seed. A skip leaves syrupy
    reading every test as selected, so it still reports a snapshot no test
    reads, while it reads a skipped test's snapshots as still in use.
    """
    if picked := config.getoption("share"):
        index, count                 = picked
        units: dict[str, list[Item]] = {}
        for item in items:
            units.setdefault(group_name(item) or item.nodeid, []).append(item)
        ranked = sorted(
            units,
            key = lambda name: (-max(map(slow_weight, units[name])), name)
        )
        turns = [*range(1, count + 1), *range(count, 0, -1)]
        skip  = mark.skip(reason=f"Runs in another share than {index}/{count}")
        for position, name in enumerate(ranked):
            if turns[position % len(turns)] != index:
                for item in units[name]:
                    item.add_marker(skip)


def share(text: str) -> tuple[int, int]:
    """
    Reads `<index>/<count>` as the share at `index` out of `count` shares.

    Raises:
        ValueError: Where `text` is no such pair, or `index` falls outside 1
                    to `count`.
    """
    index, count = map(int, text.split("/"))
    if not 1 <= index <= count:
        raise ValueError(f"No share {index} out of {count}")

    return index, count
