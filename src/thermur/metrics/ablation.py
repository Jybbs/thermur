"""
Holds `Ablation`, one slot of the composite flown against the composite
holding that slot idle on the same seeds, from the fire head through the air
a run reads and through still air, the slot kept only where its measurements
favor it, which the `ablation` step reads and `thermur fly ablation` saves.
"""

from dataclasses import replace
from numpy       import isfinite, sqrt
from pydantic    import BaseModel, InstanceOf
from xarray      import DataArray, DataTree, Dataset, concat

from thermur.controller.components import Upwind
from thermur.controller.schemas    import Component, Composite
from thermur.environment.air       import Air
from thermur.metrics.fire_head     import FireHead
from thermur.metrics.flight        import Flight
from thermur.metrics.schemas       import Plan
from thermur.metrics.sweep         import Sweep
from thermur.metrics.trials        import compared

IDLE = "idle"
"""
The name of the composite holding the slot idle, which the composite holding
the slot is measured against.
"""


class Ablation(BaseModel, extra="forbid", frozen=True, use_attribute_docstrings=True):
    """
    One slot of the composite, the component holding it idle, and the
    statistics the slot is kept on, each difference between the two
    composites compared with the standard error of the two means across
    seeds.
    """

    fire_head: FireHead = FireHead()
    """
    The place each composite launches from and roosts over in the air a run
    reads, and the scores read off the air each drone flew through there.
    """

    holds: tuple[str, ...] = ("largest_share",)
    """
    The scores `FireHead.scored` reads that the slot may lower by no more
    than the error, by default the share of the drones in the largest group
    at the flight's end.
    """

    idle: InstanceOf[Component] = Upwind(bound_m_s2=0.0)
    """
    The component the slot holds in the composite flown against, by default
    the upwind push at no strength.
    """

    lowers: tuple[str, ...] = ("heat_k", "rising_share")
    """
    The scores `FireHead.scored` reads that the slot lowers, each by more
    than the error, by default the mean excess temperature and the share of
    drone-time in air rising faster than the plant descends, each over the
    drone-time inside the air's grid.
    """

    slot: str = "updraft"
    """
    The name of the slot.
    """

    sweep: Sweep = Sweep()
    """
    The sizes and the seeds each composite flies through still air.
    """

    def composites(self, composite: Composite) -> dict[str, Composite]:
        """
        Lays out the two composites flown, the one holding the slot idle
        under `IDLE` and `composite` under the slot's name.
        """
        return {
            IDLE      : replace(composite, **{self.slot: self.idle}),
            self.slot : composite
        }

    def flown(
        self,
        air           : Air,
        composite     : Composite,
        plan          : Plan,
        *,
        follow_launch : bool = False
    ) -> DataTree:
        """
        Flies each composite through `air` to `plan` from the launch and
        under the roost `fire_head` moves, and through still air at each
        size of `sweep` as `Sweep.flown` does, each pair of flights launched
        from the same seeds.

        Returns:
            What `FireHead.scored` reads through `air`, by candidate and
            seed, under `fire`, what `Sweep.normed` reads through still air,
            by candidate, size, and seed, under `still`, and whether the
            slot is `kept`.

        Raises:
            ValueError: Where `FireHead.checked` finds the fire head outside
                        `air`.
        """
        self.fire_head.checked(air)
        composites = self.composites(composite)
        launch     = self.fire_head.plan_at(plan)
        named      = DataArray(list(composites), dims="candidate")
        fire       = concat(
            [
                self.fire_head.scored(
                    air,
                    Flight.flown(air, self.fire_head.composite_at(item), launch)
                )
                for item in composites.values()
            ],
            named
        )
        still = concat(
            [
                Sweep.normed(self.sweep.flown(item, plan, follow_launch=follow_launch))
                for item in composites.values()
            ],
            named
        )
        return DataTree.from_dict(
            {
                "/"     : Dataset({"kept": self.kept(fire, still)}),
                "fire"  : fire,
                "still" : still
            }
        )

    def kept(self, fire: Dataset, still: Dataset) -> DataArray:
        """
        Tells whether the slot is kept, which holds only where the composite
        holding it reads each statistic of `lowers` lower than the idle one
        by more than the error, reads each statistic of `holds` no lower by
        more than the error, and leaves no statistic `Sweep.estimated` reads
        out of `still` farther from its norm, at any size, by more than the
        error `Sweep.departed` reads for each composite, combined across
        the two.

        Each fire score needs at least two seeds on which both composites
        measured it. Only those seeds enter its two means and their errors.
        A still-air statistic the idle composite leaves unmeasured counts as
        no farther.

        Args:
            fire: The statistics `lowers` and `holds` name, by candidate
                  and seed.
            still: What `Sweep.normed` gathers from each composite's flights
                   through still air, by candidate, size, and seed.
        """
        departed = concat(
            [
                Sweep.departed(still.sel(candidate=name))
                for name in still["candidate"].values
            ],
            "candidate"
        )
        idle   = departed.sel(candidate=IDLE)
        held   = departed.sel(candidate=self.slot)
        margin = sqrt(held["error"] ** 2 + idle["error"] ** 2)

        def read(scores: Dataset, verdicts: list[str]) -> DataArray:
            """
            Reads whether every score of the composite holding the slot, a
            larger one favored, takes each of `verdicts` against the idle
            one's.
            """
            values = scores.to_dataarray("statistic")
            paired = isfinite(values).all("candidate")
            return (paired.sum("seed") >= 2).all() & (
                compared(IDLE, values.where(paired))[verdicts]
                .to_dataarray("verdict")
                .sel(candidate=self.slot)
                .all()
            )

        return (
            read(-fire[list(self.lowers)], ["gained", "measured"])
            & read(fire[list(self.holds)], ["held", "measured"])
            & (
                (held["departure"] - idle["departure"] <= margin)
                | ~isfinite(idle["departure"])
            ).all()
        )
