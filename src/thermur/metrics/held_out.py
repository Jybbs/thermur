"""
Holds `HeldOut`, the flights through the fires no setting is chosen on, each
flown with the roost and the launch at its front's head, beside the spread
of each statistic across those fires, which the `held_out_statistics` and
`held_out_spread` steps read.
"""

from collections.abc import Mapping
from dataclasses     import replace
from numpy           import sqrt
from pydantic        import BaseModel, Field
from typing          import Annotated
from xarray          import DataArray, Dataset, concat

from thermur.controller.schemas import Composite
from thermur.environment.wrf    import WrfOutput
from thermur.metrics.flight     import Flight
from thermur.metrics.schemas    import Plan


class HeldOut(BaseModel, extra="forbid", frozen=True, use_attribute_docstrings=True):
    """
    The flight each held-out fire is flown through, the roost's disk and the
    launch centered on the head the fire's front has `arrival` of the way
    into the flight, where a flock reads the front's heat.
    """

    arrival: Annotated[float, Field(gt=0, lt=1)] = 0.5
    """
    The share of the flight after which the front stands at the roost's
    center, by default half, so the front arrives mid-flight.
    """

    def centered(
        self,
        composite : Composite,
        output    : WrfOutput,
        plan      : Plan
    ) -> tuple[Composite, Plan]:
        """
        Moves the roost's disk and the launch's center to the head the front
        of `output` has `arrival` of the way into the flight `plan` sets,
        the launch keeping its height.

        Returns:
            The composite and the plan one fire is flown under.
        """
        at_s  = self.arrival * plan.duration_s
        times = output.dataset.Time.values
        if float(times[0]) + at_s not in times:
            raise ValueError(f"No snapshot records the front at {at_s:g} s")
        head = output.head(at_s)
        return (
            replace(composite, roost=replace(composite.roost, center_m=head)),
            plan.changed(center_m=(*head, plan.center_m[2]))
        )

    def flown(
        self,
        composite : Composite,
        outputs   : Mapping[str, WrfOutput],
        plan      : Plan
    ) -> Dataset:
        """
        Flies the flock through the air of each output of `outputs` over one
        set of seeds, each flight centered as `centered` centers it.

        Returns:
            The statistics `Flight.statistics` lays out for each flight, by
            `fire`, the name `outputs` holds each output under, and by seed.
        """
        return concat(
            [
                Flight.flown(
                    output.air,
                    *self.centered(composite, output, plan)
                ).statistics
                for output in outputs.values()
            ],
            DataArray(list(outputs), dims="fire")
        )

    @staticmethod
    def spread(table: Dataset) -> Dataset:
        """
        Averages each statistic of `table`, the statistics `flown` lays out,
        over the fires and the seeds, and measures how far it moves from
        fire to fire and from seed to seed, every fire flown over the same
        seeds. A seed some fire gives no value of a statistic is left out
        of that statistic for every fire, so each fire weighs alike and each
        seed's mean averages the same fires.

        Returns:
            Each statistic by `figure`, meaning:

            - `mean`, the mean over the seeds of each seed's mean over the
              fires
            - `deviation`, the sample standard deviation across the fires of
              each fire's mean over its seeds
            - `error`, the standard error of `mean` across the seeds, the
              sample standard deviation of each seed's mean over the fires
              divided by the square root of the count of seeds giving one
        """
        paired = table.where(table.notnull().all("fire"))
        seeds  = paired.mean("fire")
        return concat(
            [
                seeds.mean("seed"),
                paired.mean("seed").std("fire", ddof=1),
                seeds.std("seed", ddof=1) / sqrt(seeds.count("seed"))
            ],
            DataArray(["mean", "deviation", "error"], dims="figure")
        )
