"""
Holds `Ablation`, one slot of the composite flown against the composite
holding that slot idle on the same seeds, through the air a run reads and
through still air, the slot kept only where its measurements favor it, which
the `ablation` step reads and `thermur fly ablation` saves.
"""

from dataclasses import replace
from pydantic    import BaseModel, InstanceOf
from xarray      import DataArray, DataTree, Dataset, concat

from thermur.controller.components import Upwind
from thermur.controller.schemas    import Component, Composite
from thermur.environment.air       import Air
from thermur.metrics.flight        import Flight
from thermur.metrics.norms         import Norms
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

    holds: tuple[str, ...] = ("connected",)
    """
    The statistics through the air a run reads that the slot may lower by no
    more than the error, by default the share of the drones in the largest
    group at the flight's end.
    """

    idle: InstanceOf[Component] = Upwind(bound_m_s2=0.0)
    """
    The component the slot holds in the composite flown against, by default
    the upwind push at no strength.
    """

    lowers: tuple[str, ...] = ("excess_k", "rising")
    """
    The statistics through the air a run reads that the slot lowers, each by
    more than the error, by default the mean excess temperature and the
    share of drone-time in air rising faster than the plant descends.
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
        Flies each composite through `air` to `plan`, and through still air
        at each size of `sweep` as `Sweep.flown` does, each pair of flights
        launched from the same seeds.

        Returns:
            What `Flight.exposure` reads through `air` beside the share of
            the drones in the largest group at the end, by candidate and
            seed, under `fire`, what `Sweep.normed` reads through still air,
            by candidate, size, and seed, under `still`, and whether the
            slot is `kept`.
        """
        composites = self.composites(composite)
        named      = DataArray(list(composites), dims="candidate")
        fire       = concat(
            [
                (
                    (flight := Flight.flown(air, item, plan))
                    .exposure(air)
                    .assign(connected=("seed", flight.connected))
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
        more than the error, and leaves no statistic of `still` farther from
        its norm, at any size, by more than the error.

        Args:
            fire: The statistics `lowers` and `holds` name, by candidate
                  and seed.
            still: Each still-air statistic `Norms` sets a norm beside, by
                   candidate, size, and seed.
        """
        norms = Norms.shipped()

        def read(scores: Dataset, verdict: str) -> DataArray:
            """
            Reads whether every score of the composite holding the slot, a
            larger one favored, takes `verdict` against the idle one's.
            """
            return (
                compared(IDLE, scores.to_dataarray("statistic"))[verdict]
                .sel(candidate=self.slot)
                .all()
            )

        return (
            read(-fire[list(self.lowers)], "gained")
            & read(fire[list(self.holds)], "held")
            & read(
                -Dataset(
                    {
                        name: norms[name].departure(values)
                        for name, values in still.data_vars.items()
                    }
                ),
                "held"
            )
        )
