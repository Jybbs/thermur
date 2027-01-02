"""
Pins `Ablation`, meaning the two composites it flies, the flights it sets
beside each other on the same seeds from the fire head, the scores it reads
off the air each drone flew through there, and the measurements it keeps the
updraft slot's push on.
"""

from collections.abc import Callable
from common.drones   import flock_of, short, small
from dataclasses     import fields
from math            import nan
from numpy           import array, full, ones
from numpy.testing   import assert_allclose, assert_array_equal
from pytest          import MonkeyPatch, mark, param, raises
from unittest.mock   import MagicMock, create_autospec
from xarray          import DataTree, Dataset

from thermur.controller.components import Upwind
from thermur.controller.schemas    import Composite
from thermur.environment.air       import Air
from thermur.environment.wrf       import WrfOutput
from thermur.metrics.ablation      import Ablation, IDLE
from thermur.metrics.fire_head     import FireHead
from thermur.metrics.flight        import Flight
from thermur.metrics.norms         import Norms
from thermur.metrics.schemas       import Plan
from thermur.metrics.sweep         import Sweep
from thermur.pipeline.settings     import Settings

FIRE = Dataset(
    {
        "heat_k"        : (
            ("candidate", "seed"),
            [[1.2, 1.3, 1.3, 1.4], [0.9, 1.0, 1.0, 1.1]]
        ),
        "largest_share" : (
            ("candidate", "seed"),
            [[0.82, 0.83, 0.83, 0.84], [0.86, 0.87, 0.87, 0.88]]
        ),
        "rising_share"  : (
            ("candidate", "seed"),
            [[0.13, 0.14, 0.14, 0.15], [0.08, 0.09, 0.09, 0.10]]
        )
    },
    coords = {"candidate": [IDLE, "updraft"]}
)
"""
Four seeds through a fire under each composite, the one holding the updraft
slot reading 0.3 K less excess heat and 0.05 less drone-time in rising air,
each against an error of 0.05 K and 0.005, and 0.04 more of its drones in
the largest group.
"""

STILL = Dataset(
    {
        name: (("candidate", "size", "seed"), full((2, 2, 2), 1.0))
        for name in Norms.shipped().root
        if name not in Sweep.read_off
    }
    | {
        "border_density"      : (
            ("candidate", "size", "seed"),
            [[[1.2, 1.4], [1.3, 1.5]], [[1.1, 1.1], [1.05, 1.05]]]
        ),
        "group_speed_m_s"     : (
            ("candidate", "size", "seed"),
            [[[10.0, 20.0], [11.0, 21.0]]] * 2
        ),
        "neighbor_anisotropy" : (
            ("candidate", "size", "seed", "rank"),
            full((2, 2, 2, 5), [0.9, 0.9, 0.6, 0.2, 0.1])
        ),
        "polarization"        : (
            ("candidate", "size", "seed"),
            [[[0.70, 0.72], [0.74, 0.76]], [[0.70, 0.72], [0.74, 0.76]]]
        )
    },
    coords = {
        "candidate" : [IDLE, "updraft"],
        "rank"      : [1, 2, 3, 4, 5],
        "size"      : [100, 1000]
    }
)
"""
Two seeds through still air at two sizes under each composite, as
`Sweep.normed` gathers them, both reading the same polarization, 0.25 and
0.21 short of the starlings' 0.96, the same neighbor anisotropy, falling to
a third at rank 3.67, the same group speeds, each seed's faster at the
larger size, and the same value of every other statistic, beside a border
density past the norm's lower bound of one.
"""


def headed(excess: list[float], w: list[float]) -> Air:
    """
    Builds air about the fire head over the heights 0 and 500 m, holding
    `excess` and the rise `w` at each height, no horizontal wind, and air
    cooler than the warm limit.
    """
    grid = ones((2, 2, 2, 2))
    return Air.from_dataset(
        Dataset(
            {
                name: (Air.axes, grid * array(value)[:, None, None])
                for name, value in {
                    "excess"      : excess,
                    "w"           : w,
                    "temperature" : [300.0, 300.0],
                    "u"           : [0.0, 0.0],
                    "v"           : [0.0, 0.0]
                }.items()
            },
            coords = {
                "Time"        : [0.0, 100.0],
                "height"      : [0.0, 500.0],
                "south_north" : [5000.0, 6000.0],
                "west_east"   : [1500.0, 2000.0]
            }
        )
    )


def swept(monkeypatch: MonkeyPatch) -> MagicMock:
    """
    Stands in for the still-air sweep, whose flights `Sweep.flown` records
    and whose statistics `Sweep.normed` reads as the idle composite's in
    `STILL`.
    """
    monkeypatch.setattr(
        Sweep,
        "normed",
        create_autospec(
            Sweep.normed,
            return_value = STILL.sel(candidate=IDLE, drop=True)
        )
    )
    monkeypatch.setattr(
        Sweep,
        "flown",
        stand_in := create_autospec(Sweep.flown, return_value=DataTree())
    )
    return stand_in


@mark.parametrize(
    ("table", "statistic", "updraft", "kept"),
    [
        param("fire", "heat_k", [0.9, 1.0, 1.0, 1.1], True, id="every-measure-met"),
        param(
            "fire",
            "heat_k",
            [1.2, 1.3, 1.3, 1.35],
            False,
            id = "heat-lower-within-the-error"
        ),
        param("fire", "heat_k", [1.5, 1.6, 1.6, 1.7], False, id="heat-higher"),
        param(
            "fire",
            "rising_share",
            [0.13, 0.14, 0.14, 0.15],
            False,
            id = "rising-time-unchanged"
        ),
        param(
            "fire",
            "rising_share",
            [nan, nan, nan, nan],
            False,
            id = "rising-time-unread"
        ),
        param(
            "fire",
            "largest_share",
            [0.80, 0.83, 0.83, 0.84],
            True,
            id = "group-smaller-within-the-error"
        ),
        param(
            "fire",
            "largest_share",
            [0.70, 0.71, 0.71, 0.72],
            False,
            id = "group-smaller-past-the-error"
        ),
        param(
            "fire",
            "largest_share",
            [nan, nan, nan, nan],
            False,
            id = "group-unread"
        ),
        param(
            "still",
            "polarization",
            [[0.70, 0.72], [0.73, 0.76]],
            True,
            id = "norm-farther-within-the-error"
        ),
        param(
            "still",
            "polarization",
            [[0.70, 0.72], [0.60, 0.62]],
            False,
            id = "norm-farther-past-the-error-at-one-size"
        ),
        param(
            "still",
            "polarization",
            [[0.94, 0.96], [0.95, 0.97]],
            True,
            id = "norm-nearer"
        ),
        param(
            "still",
            "polarization",
            [[nan, nan], [0.74, 0.76]],
            False,
            id = "norm-unread-at-one-size"
        ),
        param(
            "still",
            "border_density",
            [[0.8, 0.8], [1.05, 1.05]],
            False,
            id = "short-of-a-lower-bound"
        ),
        param(
            "still",
            "group_speed_m_s",
            [[10.0, 10.5], [11.0, 11.5]],
            False,
            id = "speed-correlation-across-every-flight-farther"
        ),
        param(
            "still",
            "neighbor_anisotropy",
            [[[0.9, 0.0, 0.0, 0.0, 0.0], [0.9, 0.6, 0.6, 0.6, 0.0]]] * 2,
            False,
            id = "crossing-of-the-mean-anisotropy-farther"
        )
    ]
)
def test_the_slot_is_kept_only_where_every_measure_holds_past_the_error(
    kept      : bool,
    statistic : str,
    table     : str,
    updraft   : list[float] | list[list[float]]
):
    """
    Asserts that the slot is kept only where the composite holding it reads
    less excess heat and less drone-time in rising air than the idle one,
    each by more than the standard error of the two means across seeds,
    a largest group no smaller by more than that error, and no still-air
    statistic farther from its norm by more than its jackknife error at
    any size, each case changing one statistic of the composite holding
    the slot.

    The last two cases leave each seed's own speed correlation and
    anisotropy crossing as the idle composite's or within their error of it,
    while the correlation across every flight rises from 0.45 to 0.89 and
    the crossing of the mean anisotropy falls from rank 3.67 to 1.94, each
    farther from the starlings' -0.13 and 6.5 by more than the error.
    """
    tables        = {"fire": FIRE, "still": STILL}
    held          = tables[table][statistic]
    tables[table] = tables[table].assign(
        {statistic: held.copy(data=[held.sel(candidate=IDLE).values, array(updraft)])}
    )

    assert bool(Ablation().kept(**tables)) is kept


@mark.parametrize("statistic", list(FIRE.data_vars))
def test_the_slot_is_not_kept_against_an_idle_flight_left_unmeasured(statistic: str):
    """
    Asserts that a fire statistic the idle composite leaves unmeasured on
    every seed keeps the slot from being kept, however the composite holding
    it reads, since no baseline mean or error is there to compare it with.
    """
    held   = FIRE[statistic]
    unread = FIRE.assign(
        {statistic: held.copy(data=[[nan] * 4, held.sel(candidate="updraft").values])}
    )

    assert not bool(Ablation().kept(unread, STILL))


@mark.parametrize(
    ("idle", "updraft", "kept"),
    [
        param([1.0, 1.0, 2.0, 2.0], [1.0, 1.0, nan, nan], False, id="lost-hot-seeds"),
        param([1.0, 1.0, nan, nan], [0.9, 0.9, 2.0, 2.0], True, id="new-hot-seeds"),
        param([1.0, 1.0, nan, nan], [nan, nan, 0.9, 0.9], False, id="no-pairs"),
        param([1.0, 1.0, nan, nan], [nan, 0.9, 0.9, 0.9], False, id="one-pair")
    ]
)
def test_the_fire_means_and_their_errors_use_the_same_seeds(
    idle    : list[float],
    kept    : bool,
    updraft : list[float]
):
    """
    Asserts that a seed flown wholly outside the grid under one composite
    contributes no heat to either mean or its error. Fewer than two shared
    readings leave no spread across seeds to measure.
    """
    fire = FIRE.assign(heat_k=(("candidate", "seed"), [idle, updraft]))

    assert bool(Ablation().kept(fire, STILL)) is kept


def test_a_statistic_neither_composite_measures_leaves_the_slot_kept():
    """
    Asserts that a still-air statistic unread under both composites at one
    size, as a small flock leaves some, counts as no farther from its norm.
    """
    unread = STILL.assign(
        polarization = STILL["polarization"].where(STILL["size"] != 100)
    )

    assert bool(Ablation().kept(FIRE, unread))


def test_an_ablation_flies_the_composite_against_the_one_holding_the_slot_idle():
    """
    Asserts that an ablation lays out the composite holding the updraft
    slot's push at no strength under `IDLE` first and the composite it was
    handed under the slot's name, the two sharing every other slot.
    """
    composite  = Composite.from_settings(Settings())
    composites = Ablation().composites(composite)

    assert list(composites) == [IDLE, "updraft"]
    assert composites["updraft"] is composite
    assert composites[IDLE].updraft == Upwind(bound_m_s2=0.0)
    assert {
        slot.name
        for slot in fields(Composite)
        if getattr(composites[IDLE], slot.name) is not getattr(composite, slot.name)
    } == {"updraft"}


@mark.parametrize(
    ("air", "match"),
    [
        param(
            lambda: WrfOutput.from_settings(small()).air,
            "falls outside the air",
            id = "short-of-the-fire-head"
        ),
        param(Air.still, r"no \['temperature'\] channel", id="holding-no-temperature")
    ]
)
def test_an_ablation_refuses_air_it_cannot_score_the_fire_head_in(
    air         : Callable[[], Air],
    match       : str,
    monkeypatch : MonkeyPatch
):
    """
    Asserts that an ablation refuses to fly through air whose ground ends
    short of the fire head's 5,460 m north, as the parametric threat's does,
    since every drone there would read the grid's edge values, and through
    air holding no temperature to score, as still air holds none.
    """
    monkeypatch.setattr(Flight, "flown", flown := create_autospec(Flight.flown))
    swept(monkeypatch)

    with raises(ValueError, match=match):
        Ablation().flown(air(), Composite.from_settings(Settings()), short())

    flown.assert_not_called()


@mark.parametrize(
    ("heat_k", "kept"),
    [param(1.0, True, id="lower-heat"), param(1.3, False, id="the-same-heat")]
)
def test_a_flown_ablation_sets_both_composites_flights_beside_each_other(
    heat_k      : float,
    kept        : bool,
    monkeypatch : MonkeyPatch
):
    """
    Asserts that a flown ablation flies both composites through the same
    air to the same plan, and so from the same seeds, each launched from and
    roosting over the fire head, and through the still-air sweep under the
    same launch rule, laying the fire's scores out by candidate and seed,
    the still-air statistics by candidate, size, and seed, and the verdict
    `kept` reads from the two tables.
    """
    air     = headed(excess=[0.0, 0.0], w=[0.0, 0.0])
    head    = FireHead()
    plan    = short()
    flights = []

    def flown(air: Air, composite: Composite, plan: Plan) -> Composite:
        """
        Records the flight's air, the centers of its roost and its launch,
        and whether its updraft slot pushes, and hands back its composite.
        """
        flights.append((air, composite.roost.center_m, plan.center_m[:2], plan.seeds))
        return composite

    def scored(head: FireHead, air: Air, composite: Composite, /) -> Dataset:
        """
        Scores a flight by whether the updraft slot of the composite it flew
        under pushes.
        """
        pushes = composite.updraft != Upwind(bound_m_s2=0.0)
        return Dataset(
            {
                "heat_k"        : ("seed", [heat_k if pushes else 1.3] * 2),
                "largest_share" : ("seed", [0.83] * 2),
                "rising_share"  : ("seed", [0.09 if pushes else 0.14] * 2)
            }
        )

    monkeypatch.setattr(Flight, "flown", flown)
    monkeypatch.setattr(FireHead, "scored", scored)
    sweep = swept(monkeypatch)

    tree = Ablation().flown(
        air,
        Composite.from_settings(Settings(plan=plan)),
        plan,
        follow_launch = True
    )

    assert flights == [(air, head.center_m, head.center_m, plan.seeds)] * 2
    assert [(call.args[2], call.kwargs) for call in sweep.call_args_list] == [
        (plan, {"follow_launch": True})
    ] * 2
    assert tree["fire"]["candidate"].values.tolist() == [IDLE, "updraft"]
    assert dict(tree["fire"].sizes) == {"candidate": 2, "seed": 2}
    assert set(tree["fire"].data_vars) == {"heat_k", "largest_share", "rising_share"}
    assert dict(tree["still"].sizes) == {
        "candidate" : 2,
        "rank"      : 5,
        "seed"      : 2,
        "size"      : 2
    }
    assert bool(tree["kept"]) is kept


@mark.parametrize(
    ("excess", "w", "heat_k"),
    [
        param([0.0, 10.0], [0.0, 10.0], 2.0, id="a-drone-past-the-grid"),
        param([2.0, 2.0], [3.0, 3.0], 2.0, id="air-at-the-descent-bound")
    ]
)
def test_a_flown_ablation_scores_the_air_inside_the_grid_and_the_groups_a_hop_joins(
    excess      : list[float],
    heat_k      : float,
    monkeypatch : MonkeyPatch,
    w           : list[float]
):
    """
    Asserts that each composite's scores from the fire head leave out the
    drone above the 500 m top of the grid, which would read its edge's 10 K
    and 10 m/s, read air holding the 3 m/s descent bound at every point as
    rising no faster than it, and count two drones 48 m apart, inside the
    50 m the radio carries but past the 45 m hop that joins a group, as two
    groups, so the largest holds a third of the flock.
    """
    plan = short(drones=3, neighbors=1)
    spot = array(
        [[1700.0, 5460.0, 100.0], [1748.0, 5460.0, 100.0], [1700.0, 5460.0, 550.0]]
    )

    def flown(air: Air, composite: Composite, plan: Plan) -> Flight:
        """
        Lays the flight out by hand, every frame holding the drones at the
        same spots.
        """
        shape = (plan.seeds, plan.frames, 3, 3)
        return Flight(
            composite = composite,
            frames    = flock_of(spot * ones(shape), full(shape, 0.0)),
            plan      = plan
        )

    monkeypatch.setattr(Flight, "flown", flown)
    swept(monkeypatch)

    fire = Ablation().flown(
        headed(excess, w),
        Composite.from_settings(Settings(plan=plan)),
        plan
    )["fire"]

    assert_allclose(fire["heat_k"], heat_k, rtol=1e-6)
    assert_array_equal(fire["rising_share"], 0.0)
    assert_allclose(fire["largest_share"], 1 / 3)
