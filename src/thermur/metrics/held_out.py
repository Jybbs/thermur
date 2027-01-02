"""
Holds `HeldOut`, the flights through the fires no setting is chosen on, each
flown with the roost and the launch at its front's head, beside the spread
of each statistic across those fires, which the `held_out_statistics` and
`held_out_spread` steps read.
"""

from collections.abc import Mapping
from dataclasses     import replace
from jax             import jit, vmap
from numpy           import asarray, diff, finfo, linalg, ndarray, sqrt
from pydantic        import BaseModel, Field
from typing          import Annotated
from xarray          import DataArray, Dataset, concat

from thermur.controller.schemas import Composite
from thermur.environment.air    import Air
from thermur.environment.wrf    import WrfOutput
from thermur.metrics.flight     import Flight, grouped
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

    warm_k: float = 323.15
    """
    The upper operating temperature of 50 °C in kelvin.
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

    def compared(self, composite: Composite, output: WrfOutput, plan: Plan) -> Dataset:
        """
        Flies the same launch and seeds with and without fire cues. Scores
        both paths in the original air and subtracts within each seed before
        averaging so the error measures the paired difference.
        """
        composite, plan = self.centered(composite, output, plan)
        air             = output.air
        flight          = Flight.flown(air, composite, plan)
        fire            = self.scored(air, flight)
        quiet           = self.scored(air, Flight.flown(output.quiet, composite, plan))
        scores          = concat(
            [fire, quiet, fire - quiet],
            DataArray(["fire", "quiet", "fire_quiet"], dims="condition")
        )
        return flight.statistics.assign(scores)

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
            The flight statistics and the paired fire scores by `fire`,
            the name `outputs` holds each output under, and by seed.
        """
        return concat(
            [self.compared(composite, output, plan) for output in outputs.values()],
            DataArray(list(outputs), dims="fire")
        ).assign_attrs(
            drones     = plan.drones,
            duration_s = plan.duration_s,
            fires      = list(outputs),
            seed       = plan.seed,
            seeds      = plan.seeds
        )

    def scored(self, air: Air, flight: Flight) -> Dataset:
        """
        Scores each seed on the saved frames, each standing for the time
        since the previous one. A drone outside the grid contributes no
        reading of the air. A drone never inside it has no dose and no count
        of seconds above the limit, and `quantiled` summarizes both across
        each seed's drones.
        """
        plan   = flight.plan
        spots  = asarray(flight.frames.positions)
        origin = asarray((0.0, *air.origin[1:]), dtype=spots.dtype)
        span   = (asarray(air.channels.shape[1:]) - 1) * asarray(air.spacing)
        last   = (origin + span).astype(spots.dtype)
        xyz    = spots[..., ::-1]
        inside = DataArray(
            ((xyz >= origin[1:]) & (xyz <= last[1:])).all(-1)
            & (plan.times.astype(spots.dtype)[:, None] <= last[0]),
            dims = ("seed", "frame", "drone")
        )
        seen   = inside.any("frame")
        bounds = {"temperature": self.warm_k, "w": flight.composite.plant.descent_m_s}
        limits = asarray(
            [bounds.get(name, 0.0) for name in air.names],
            dtype = air.channels.dtype
        )
        bounded = replace(
            air,
            channels = air.channels - limits[:, None, None, None, None]
        )
        read = {
            name: DataArray(asarray(value), dims=inside.dims).where(inside)
            for name, value in sampled_path(bounded, spots, plan.times).items()
        }
        dose     = read["excess"].sum("frame", min_count=1) * plan.frame_s
        reached  = seen.any("drone")
        hot      = read["temperature"] > 0
        hot_s    = (hot.sum("frame") * plan.frame_s).where(seen)
        closest  = read["front"].min(("frame", "drone"))
        diagonal = linalg.norm(span[-2:]) * (1 + finfo(air.channels.dtype).resolution)
        offsets  = spots[:, -1] - spots[:, -1].mean(1, keepdims=True)
        late     = plan.times > plan.times[-1] - 30
        groups   = [
            [grouped(frame, flight.reach_m).max() + 1 for frame in seed]
            for seed in spots
        ]
        return Dataset(
            {
                "above_share"      : ("seed", (spots[..., 2] > last[1]).mean((1, 2))),
                "closest_m"        : closest.where(closest <= diagonal),
                "dose_k_s"         : dose,
                **quantiled("dose_{}_k_s", reached, dose),
                "end_polarization" : (
                    "seed",
                    asarray(flight.frames.polarization)[:, late].mean(1)
                ),
                "end_radius_m"     : ("seed", sqrt((offsets**2).sum(-1).mean(-1))),
                "excess_k"         : read["excess"].mean(("frame", "drone")),
                "giant_fraction"   : ("seed", flight.giant_fraction),
                "hot_s"            : hot_s,
                **quantiled("hot_{}_s", reached, hot_s),
                "hot_share"        : (
                    hot.any("frame")
                       .where(seen)
                       .mean("drone")
                ),
                "hottest_k": self.warm_k + read["temperature"].max(("frame", "drone")),
                "polarization" : ("seed", flight.polarization),
                "rising_share" : (read["w"] > 0).where(inside).mean(
                    ("frame", "drone")
                ),
                "splits"       : ("seed", diff(groups, axis=1).clip(0).sum(-1))
            }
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
        ).assign_attrs(table.attrs)


def quantiled(name: str, reached: DataArray, values: DataArray) -> dict[str, DataArray]:
    """
    Summarizes `values`, which hold one figure for each drone, across the
    drones of each seed. A seed `reached` marks as never inside the grid has
    no summary.

    Returns:
        Each seed's median, 90th percentile, and maximum, each under `name`
        with `median`, `p90`, or `max` filling its braces.
    """
    quantiles = (
        values.where(reached, 0.0)
              .quantile([0.5, 0.9], "drone")
              .where(reached)
    )
    return {
        name.format("median") : quantiles.isel(drop=True, quantile=0),
        name.format("p90")    : quantiles.isel(drop=True, quantile=1),
        name.format("max")    : values.max("drone")
    }


@jit
def sampled_path(air: Air, positions: ndarray, times: ndarray) -> dict[str, ndarray]:
    """
    Samples the air at each drone's position by seed and frame.
    """
    return vmap(vmap(air.sampled, in_axes=(0, 0)), in_axes=(0, None))(positions, times)
