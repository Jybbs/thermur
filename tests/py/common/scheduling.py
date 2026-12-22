"""
Schedules slow tests ahead of the remaining suite after `pytest-randomly`
shuffles the collection, keeps tests sharing an `xdist_group` mark
consecutive on one worker, and pairs `LoadGroupScheduling` with a tail
cushion so no slow test queues behind another slow test still running on the
same worker. The `-p` option in `addopts` loads this module as a plugin, and
`tests/py/scheduling.py` checks it.
"""

from pytest       import Config, Item, hookimpl
from xdist.remote import Producer
from xdist.scheduler.loadgroup import LoadGroupScheduling
from xdist.scheduler.protocol  import Scheduling
from xdist.workermanage        import WorkerController


class SlowFirstScheduling(LoadGroupScheduling):
    """
    Distributes `loadgroup` work units in collection order while holding at
    most one front-of-queue work unit per worker at a time.

    `pytest-xdist` workers need a second queued item before starting the
    first so pytest knows `nextitem` during teardown. When a worker already
    holds an unfinished front-of-queue unit and needs that second item,
    this scheduler draws it from the back of the queue rather than locking a
    second slow unit behind the running one.
    """

    def __init__(self, config: Config, log: Producer | None = None):
        """
        Initializes the scheduler and tracks which work units came from the
        front of the queue.
        """
        super().__init__(config, log)
        self._front   : set[str]              = set()
        self._indices : dict[str, int] | None = None

    def _assign_work_unit(self, node: WorkerController, *, last: bool = False):
        """
        Pops one work unit from the front (`last=False`) or back
        (`last=True`) of `workqueue` and sends its remaining test indices
        to `node`.
        """
        assert self.workqueue

        scope, work_unit = self.workqueue.popitem(last=last)
        if not last:
            self._front.add(scope)

        self.assigned_work.setdefault(node, {})[scope] = work_unit

        if self._indices is None:
            self._indices = {
                nodeid: index
                for index, nodeid in enumerate(self.registered_collections[node])
            }
        indices = [
            self._indices[nodeid]
            for nodeid, completed in work_unit.items()
            if not completed
        ]
        node.send_runtest_some(indices)

    def _has_pending_front(self, node: WorkerController) -> bool:
        """
        Reports whether `node` still holds any unfinished item from a
        front-of-queue work unit.
        """
        return any(
            scope in self._front and not all(unit.values())
            for scope, unit in self.assigned_work[node].items()
        )

    def _reschedule(self, node: WorkerController):
        """
        Sends `node` one work unit once fewer than two tests remain pending
        on it, drawing from the back while `node` still holds an unfinished
        front unit and from the front otherwise.
        """
        if node.shutting_down:
            return
        if not self.workqueue:
            node.shutdown()
            return
        if self._pending_of(self.assigned_work[node]) >= 2:
            return

        self._assign_work_unit(node, last=self._has_pending_front(node))


def group_name(item: Item) -> str | None:
    """
    Returns the canonical `xdist_group` name `item` carries, matching how
    `pytest-xdist` combines multiple `xdist_group` marks, or `None` where
    `item` carries none.
    """
    names = {
        str(marker.args[0] if marker.args else marker.kwargs.get("name", "default"))
        for marker in item.iter_markers("xdist_group")
    }
    return "_".join(sorted(names)) if names else None


@hookimpl(trylast=True)
def pytest_collection_modifyitems(config: Config, items: list[Item]):
    """
    Orders `slow` items and `xdist_group` units ahead of fast items
    in descending weight order, keeping members of each `xdist_group`
    consecutive while preserving the relative order `pytest-randomly` set
    within every group and across equal-weight or fast items.

    Under `--dist=loadgroup`, also appends `@<group>` onto `item._id` when
    `pytest-xdist` has not already updated `item.nodeid`, since pytest 9
    reads `nodeid` from `Node._id` rather than `Node._nodeid`.
    """
    first_seen   : dict[str, int]   = {}
    group_weight : dict[str, float] = {}
    item_groups  : list[str | None] = []
    item_weights : list[float]      = []

    for index, item in enumerate(items):
        group  = group_name(item)
        weight = slow_weight(item)
        item_groups.append(group)
        item_weights.append(weight)
        if group is not None:
            first_seen.setdefault(group, index)
            group_weight[group] = max(group_weight.get(group, 0.0), weight)

    if config.getoption("loadgroup", False):
        for item, group in zip(items, item_groups, strict=True):
            if (
                group           is not None
                and item.parent is not None
                and not item.nodeid.endswith(f"@{group}")
            ):
                item._id = item.parent.id.child(f"{item.name}@{group}")

    ranked = [
        (
            -(group_weight[group] if group is not None else weight),
            0 if group is not None else 1,
            first_seen[group] if group is not None else index,
            index, item
        )
        for index, (item, group, weight) in enumerate(
            zip(items, item_groups, item_weights, strict=True)
        )
    ]
    ranked.sort(key=lambda entry: (entry[0], entry[1], entry[2], entry[3]))
    items[:] = [entry[4] for entry in ranked]


def pytest_xdist_make_scheduler(config: Config, log: Producer) -> Scheduling | None:
    """
    Returns `SlowFirstScheduling` for `--dist=loadgroup`, leaving every
    other distribution mode to `pytest-xdist`.
    """
    if config.getvalue("dist") == "loadgroup":
        return SlowFirstScheduling(config, log)

    return None


def slow_weight(item: Item) -> float:
    """
    Returns the scheduling weight `item` carries on its `slow` marks, taking
    the largest positive weight, `1.0` where only bare `slow` marks are
    present, and `0.0` where `item` carries no `slow` mark.

    Raises:
        ValueError: Where a `slow` mark carries a non-positive weight.
    """
    weights: list[float] = []
    for marker in item.iter_markers("slow"):
        weight = float(marker.args[0]) if marker.args else 1.0
        if weight <= 0:
            raise ValueError(f"A `slow` mark weight must be positive, got {weight}")
        weights.append(weight)
    return max(weights, default=0.0)
