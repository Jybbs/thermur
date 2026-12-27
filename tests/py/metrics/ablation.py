"""
Pins `Ablation`, meaning the two composites it flies, the flights it sets
beside each other on the same seeds, and the measurements it keeps the
updraft slot's push on.
"""

from common.drones import short, still_air
from dataclasses   import fields
from math          import nan
from numpy         import array
from pytest        import MonkeyPatch, mark, param
from types         import SimpleNamespace
from unittest.mock import create_autospec
from xarray        import DataTree, Dataset

from thermur.controller.components import Upwind
from thermur.controller.schemas    import Composite
from thermur.environment.air       import Air
from thermur.metrics.ablation      import Ablation, IDLE
from thermur.metrics.flight        import Flight
from thermur.metrics.schemas       import Plan
from thermur.metrics.sweep         import Sweep
from thermur.pipeline.settings     import Settings

FIRE = Dataset(
    {
        "connected" : (
            ("candidate", "seed"),
            [[0.82, 0.83, 0.83, 0.84], [0.86, 0.87, 0.87, 0.88]]
        ),
        "excess_k"  : (
            ("candidate", "seed"),
            [[1.2, 1.3, 1.3, 1.4], [0.9, 1.0, 1.0, 1.1]]
        ),
        "rising"    : (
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
        "border_density" : (
            ("candidate", "size", "seed"),
            [[[1.2, 1.4], [1.3, 1.5]], [[1.1, 1.1], [1.05, 1.05]]]
        ),
        "polarization"   : (
            ("candidate", "size", "seed"),
            [[[0.70, 0.72], [0.74, 0.76]], [[0.70, 0.72], [0.74, 0.76]]]
        )
    },
    coords = {"candidate": [IDLE, "updraft"], "size": [100, 1000]}
)
"""
Two seeds through still air at two sizes under each composite, both reading
the same polarization, 0.25 and 0.21 short of the starlings' 0.96, and a
border density past the norm's lower bound of one.
"""


@mark.parametrize(
    ("table", "statistic", "updraft", "kept"),
    [
        param("fire", "excess_k", [0.9, 1.0, 1.0, 1.1], True, id="every-measure-met"),
        param(
            "fire",
            "excess_k",
            [1.2, 1.3, 1.3, 1.35],
            False,
            id = "heat-lower-within-the-error"
        ),
        param("fire", "excess_k", [1.5, 1.6, 1.6, 1.7], False, id="heat-higher"),
        param(
            "fire",
            "rising",
            [0.13, 0.14, 0.14, 0.15],
            False,
            id = "rising-time-unchanged"
        ),
        param("fire", "rising", [nan, nan, nan, nan], False, id="rising-time-unread"),
        param(
            "fire",
            "connected",
            [0.80, 0.83, 0.83, 0.84],
            True,
            id = "group-smaller-within-the-error"
        ),
        param(
            "fire",
            "connected",
            [0.70, 0.71, 0.71, 0.72],
            False,
            id = "group-smaller-past-the-error"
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
    statistic farther from its norm by more than it at any size, each case
    changing one statistic of the composite holding the slot.
    """
    tables        = {"fire": FIRE, "still": STILL}
    held          = tables[table][statistic]
    tables[table] = tables[table].assign(
        {statistic: held.copy(data=[held.sel(candidate=IDLE).values, array(updraft)])}
    )

    assert bool(Ablation().kept(**tables)) is kept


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
    ("excess_k", "kept"),
    [param(1.0, True, id="lower-heat"), param(1.3, False, id="the-same-heat")]
)
def test_a_flown_ablation_sets_both_composites_flights_beside_each_other(
    excess_k    : float,
    kept        : bool,
    monkeypatch : MonkeyPatch
):
    """
    Asserts that a flown ablation flies both composites through the same
    air to the same plan, and so from the same seeds, and through the
    still-air sweep under the same launch rule, laying the fire's scores out
    by candidate and seed, the still-air statistics by candidate, size, and
    seed, and the verdict `kept` reads from the two tables.
    """
    air     = still_air()
    plan    = short()
    flights = []

    def flown(air: Air, composite: Composite, plan: Plan) -> SimpleNamespace:
        """
        Records the flight and scores it by whether the updraft slot pushes.
        """
        flights.append((air, plan))
        pushes = composite.updraft.bound_m_s2 > 0
        return SimpleNamespace(
            connected = array([0.83, 0.83]),
            exposure  = lambda read: Dataset(
                {
                    "excess_k" : ("seed", [excess_k if pushes else 1.3] * 2),
                    "rising"   : ("seed", [0.09 if pushes else 0.14] * 2)
                }
            )
        )

    monkeypatch.setattr(Flight, "flown", flown)
    monkeypatch.setattr(
        Sweep,
        "flown",
        swept := create_autospec(
            Sweep.flown,
            return_value = DataTree.from_dict(
                {
                    "9": Dataset(
                        {"polarization": ("seed", array([0.7, 0.72, 0.74]))},
                        attrs = {"drones": 9}
                    )
                }
            )
        )
    )

    tree = Ablation().flown(
        air,
        Composite.from_settings(Settings(plan=plan)),
        plan,
        follow_launch = True
    )

    assert flights == [(air, plan)] * 2
    assert [(call.args[2], call.kwargs) for call in swept.call_args_list] == [
        (plan, {"follow_launch": True})
    ] * 2
    assert tree["fire"]["candidate"].values.tolist() == [IDLE, "updraft"]
    assert dict(tree["fire"].sizes) == {"candidate": 2, "seed": 2}
    assert set(tree["fire"].data_vars) == {"connected", "excess_k", "rising"}
    assert dict(tree["still"].sizes) == {"candidate": 2, "seed": 3, "size": 1}
    assert bool(tree["kept"]) is kept
