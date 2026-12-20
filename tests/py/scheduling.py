"""
Pins the collection ordering and xdist worker scheduler `common.scheduling`
supplies, meaning descending weight order for `slow` tests ahead of fast
tests, preserved `pytest-randomly` order among fast tests, single-worker
execution of `xdist_group` module fixtures across workers and in one
process, and tail-padded `SlowFirstScheduling` distribution.
"""

from collections     import Counter
from common.children import nested
from common.scheduling import (
    SlowFirstScheduling,
    pytest_xdist_make_scheduler,
    slow_weight
)
from os      import pathsep
from pathlib import Path
from pytest  import Config, MonkeyPatch, TempPathFactory, mark, param, raises
from sys     import executable
from types   import SimpleNamespace


class FakeWorker:
    """
    Records the test indices and shutdown signals a scheduler sends to one
    stand-in worker node.
    """

    def __init__(self, identifier: str):
        """
        Initializes the stand-in worker under `identifier`.
        """
        self.gateway               = SimpleNamespace(id=identifier)
        self.sent: list[list[int]] = []
        self.shutting_down         = False

    def send_runtest_some(self, indices: list[int]):
        """
        Records each batch of test indices the scheduler assigns.
        """
        self.sent.append(list(indices))

    def shutdown(self):
        """
        Marks the worker as shutting down.
        """
        self.shutting_down = True


def fake_config(dist: str, *, workers: int = 2) -> SimpleNamespace:
    """
    Returns a stand-in pytest config holding `dist` and `workers` popen
    specs for unit-testing `SlowFirstScheduling` and its hook.
    """
    option = SimpleNamespace(
        dist             = dist,
        loadscopereorder = False,
        tx               = ["popen"] * workers
    )
    return SimpleNamespace(
        getvalue = lambda name: getattr(option, name),
        option   = option
    )


@mark.parametrize(
    "workers",
    [param(["--numprocesses=0"], id="single-process"), param(["-n", "2"], id="xdist")]
)
def test_grouped_module_fixture_runs_once_per_parametrization(
    monkeypatch      : MonkeyPatch,
    pytestconfig     : Config,
    tmp_path         : Path,
    tmp_path_factory : TempPathFactory,
    workers          : list[str]
):
    """
    Asserts that every parametrization of a grouped module-scoped fixture
    builds once per run and keeps all its tests on one worker under both
    single-process and multi-worker `loadgroup` execution across shuffled
    seeds.
    """
    root = pytestconfig.rootpath
    log  = tmp_path / "setups.log"
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)
    monkeypatch.setenv("PYTHONPATH", pathsep.join(map(str, [root, root / "tests/py"])))
    (tmp_path / "pytest.toml").write_text("", encoding="utf-8")
    (tmp_path / "test_grouped.py").write_text(
        "from os import environ\n"
        "from pathlib import Path\n"
        "from pytest import FixtureRequest, fixture, mark, param\n\n"
        f"LOG = Path({str(log)!r})\n\n"
        "@fixture(\n"
        "    params = [\n"
        "        param(\n"
        "            'two', id='two',\n"
        "            marks=[mark.slow(120), mark.xdist_group('g-two')]\n"
        "        ),\n"
        "        param(\n"
        "            'five', id='five',\n"
        "            marks=[mark.slow(300), mark.xdist_group('g-five')]\n"
        "        )\n"
        "    ],\n"
        "    scope = 'module'\n"
        ")\n"
        "def shared(request: FixtureRequest) -> str:\n"
        "    worker = environ.get('PYTEST_XDIST_WORKER', 'master')\n"
        "    with LOG.open('a', encoding='utf-8') as handle:\n"
        "        handle.write(f'{request.param}:{worker}\\n')\n"
        "    return request.param\n\n"
        + "".join(
            f"@mark.slow\ndef test_grouped_{index}(shared: str):\n"
            "    assert shared in ('two', 'five')\n\n"
            for index in range(5)
        )
        + "".join(f"def test_fast_{index}():\n    pass\n\n" for index in range(8)),
        encoding = "utf-8"
    )

    for seed in (11, 29):
        log.write_text("", encoding="utf-8")
        ran = nested(
            [
                executable, "-m", "pytest",
                *workers,
                "--dist=loadgroup", "--no-loadscope-reorder", "-p",
                "no:cacheprovider", "-p", "common.scheduling",
                f"--randomly-seed={seed}",
                tmp_path
            ],
            tmp_path_factory,
            check = True,
            cwd   = tmp_path
        )
        assert "18 passed" in ran.stdout
        entries = [line.split(":")[0] for line in log.read_text().splitlines()]
        assert Counter(entries) == {"five": 1, "two": 1}


def test_make_scheduler_returns_slow_first_only_for_loadgroup():
    """
    Asserts that `pytest_xdist_make_scheduler` supplies
    `SlowFirstScheduling` only when `--dist=loadgroup` is selected.
    """
    assert isinstance(
        pytest_xdist_make_scheduler(fake_config("loadgroup"), None),
        SlowFirstScheduling
    )
    assert pytest_xdist_make_scheduler(fake_config("worksteal"), None) is None


@mark.parametrize("weight", [0, -5])
def test_non_positive_slow_weight_is_refused(weight: int):
    """
    Asserts that `slow_weight` rejects zero or negative weights so invalid
    scheduling weights fail at collection time.
    """
    item = SimpleNamespace(iter_markers=lambda _: [SimpleNamespace(args=(weight,))])

    with raises(ValueError, match="positive"):
        slow_weight(item)


def test_slow_first_scheduling_pads_with_tail_units_and_runs_every_test_once():
    """
    Asserts that `SlowFirstScheduling` assigns the heaviest front units to
    each worker first, cushions single-item front units from the back of the
    queue instead of queuing a second slow unit behind a running one, hands
    the next slow unit to whichever worker finishes first, and schedules
    every test exactly once.
    """
    collection = [
        "t.py::slow_0", "t.py::slow_1", "t.py::slow_2",
        "t.py::fast_0", "t.py::fast_1", "t.py::fast_2"
    ]
    scheduler     = SlowFirstScheduling(fake_config("loadgroup", workers=2))
    first, second = FakeWorker("gw0"), FakeWorker("gw1")
    for worker in (first, second):
        scheduler.add_node(worker)
        scheduler.add_node_collection(worker, collection)

    scheduler.schedule()

    assert first.sent == [[0], [5]]
    assert second.sent == [[1], [4]]

    scheduler.mark_test_complete(second, 1)
    assert second.sent[-1] == [2]

    scheduler.mark_test_complete(second, 4)
    assert second.sent[-1] == [3]

    scheduler.mark_test_complete(first, 0)
    scheduler.mark_test_complete(first, 5)
    scheduler.mark_test_complete(second, 2)
    scheduler.mark_test_complete(second, 3)

    assigned = [
        index
        for worker in (first, second)
        for batch in worker.sent
        for index in batch
    ]
    assert sorted(assigned) == list(range(len(collection)))
    assert first.shutting_down and second.shutting_down


def test_slow_items_run_first_in_descending_weight_order_while_fast_items_stay_random(
    monkeypatch      : MonkeyPatch,
    pytestconfig     : Config,
    tmp_path         : Path,
    tmp_path_factory : TempPathFactory
):
    """
    Asserts that weighted `slow` tests collect ahead of bare `slow` tests
    in descending weight order, that fast tests follow them, and that fast
    tests still shuffle across `pytest-randomly` seeds.
    """
    root = pytestconfig.rootpath
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)
    monkeypatch.setenv("PYTHONPATH", pathsep.join(map(str, [root, root / "tests/py"])))
    (tmp_path / "pytest.toml").write_text("", encoding="utf-8")
    (tmp_path / "test_order.py").write_text(
        "from pytest import mark\n\n"
        "@mark.slow(120)\n"
        "def test_medium():\n    pass\n\n"
        "@mark.slow(300)\n"
        "def test_heavy():\n    pass\n\n"
        "@mark.slow\n"
        "def test_bare():\n    pass\n\n"
        + "".join(f"def test_fast_{index}():\n    pass\n\n" for index in range(10)),
        encoding = "utf-8"
    )

    orders = [
        [
            line.split("::")[-1]
            for line in nested(
                [
                    executable, "-m", "pytest",
                    "--collect-only", "-q", "--numprocesses=0",
                    "-p", "no:cacheprovider",
                    "-p", "common.scheduling",
                    f"--randomly-seed={seed}",
                    tmp_path
                ],
                tmp_path_factory,
                check = True,
                cwd   = tmp_path
            ).stdout.splitlines()
            if "::test_" in line
        ]
        for seed in (1, 2)
    ]

    for order in orders:
        assert order[:3] == ["test_heavy", "test_medium", "test_bare"]
        assert set(order[3:]) == {f"test_fast_{index}" for index in range(10)}
    assert orders[0][3:] != orders[1][3:]
