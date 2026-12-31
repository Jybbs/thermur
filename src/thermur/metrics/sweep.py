"""
Holds `Sweep`, the flock flown through still air at each of several sizes
over one set of seeds, beside the same flock held at its cruise speed, which
the `sweep` step reads, and the slope of each statistic against the size on
logarithmic axes. The `fire_sweep` step pairs flights by approach speed.
"""

from dataclasses import replace
from numpy       import array_equal, asarray, finfo, isfinite, log, nan, ndarray
from pydantic    import BaseModel
from scipy.stats import linregress
from xarray      import DataArray, DataTree, Dataset, concat

from thermur.controller.schemas  import Composite, Escape
from thermur.environment.air     import Air
from thermur.environment.schemas import Count, ParametricThreat, Positive
from thermur.environment.wrf     import WrfOutput
from thermur.metrics.flight      import Flight
from thermur.metrics.schemas     import Plan
from thermur.pipeline.settings   import Settings

CONTROL = "fixed"
"""
The name of the child under each size holding the flight whose speed slot
holds each drone at the cruise speed.
"""


class Sweep(BaseModel, extra="forbid", frozen=True, use_attribute_docstrings=True):
    """
    The sizes, the seeds, and the run length of a sweep through still air,
    each size's run long enough to span `spans` of the slower of the two
    relaxation times a short pilot flight of that size shows.
    """

    approaches_m_s: tuple[Positive, ...] = (1.0, 5.0, 10.0)
    """
    The front speeds in meters per second the fire sweep flies, from the
    parametric threat's default to the flock's cruise speed, with half the
    cruise between.
    """

    longest_s: Positive = 600.0
    """
    The longest run past the settling a size flies, in seconds, which holds
    the sweep's wall time and the frames a size keeps in memory bounded.
    """

    pilot_s: Positive = 120.0
    """
    The length of the pilot flight each size's relaxation times are read
    from, and the shortest run past the settling a size flies, in seconds.
    """

    pilot_seeds: Count = 2
    """
    The launches each size's pilot flight flies.
    """

    seeds: Count = 10
    """
    The launches each size flies together under `vmap`.
    """

    sizes: tuple[Count, ...] = (10, 30, 100, 300, 1000, 3000)
    """
    The flock sizes, about evenly spaced on a logarithmic axis.
    """

    spans: Positive = 10.0
    """
    The relaxation times a run spans past the settling.
    """

    def approached(self, composite: Composite, settings: Settings) -> Dataset:
        """
        Flies the plan against each approaching front, with the same seeds
        and wind without the fire and with the thermal response alone.
        Compares each path on the same field, subtracting within each seed.
        A pair favors the turn only if the escape reduces the mean excess
        without increasing the final radius against the thermal control.
        With the escape's turn off, the default, the fire path flies the
        thermal control's motion, so no pair favors it. The plan keeps its
        own length and size so this sweep can run independently of the long
        still-air pilots. The quiet path is flown again only at a speed
        whose air with no fire differs from that of the speed before it.

        Returns:
            Each path's statistics by speed, condition, and seed.

        Raises:
            ValueError: Where the plan outlasts the parametric threat, the
                        crop leaves no ambient median, or the settings name
                        a simulation.
        """
        plan    = settings.plan
        threat  = settings.threat
        horizon = max(plan.duration_s, float(plan.times[-1]))
        if settings.simulation is not None:
            raise ValueError("The fire sweep takes a parametric threat")
        span = threat.grid.span_s
        if horizon > span + max(horizon, span) * finfo(float).resolution:
            raise ValueError("The fire sweep outlasts the threat's snapshots")

        trials   = []
        previous = None
        for speed in self.approaches_m_s:
            front = ParametricThreat.model_validate(
                threat.model_dump() | {"speed_m_s": speed}
            )
            output = WrfOutput.from_threat(front, crop=settings.crop)
            output.check_crop(front)
            times       = output.dataset.Time.values
            first, last = times[[0, -1]].astype(float)
            # Each endpoint rounds once in minutes and again in seconds.
            tolerance = (first + last) * finfo(times.dtype).eps
            if first == last or horizon > last - first + tolerance:
                raise ValueError("The fire sweep outlasts the cropped snapshots")

            air     = output.air
            flight  = Flight.flown(air, composite, plan)
            alarmed = flight.alarmed
            fire    = flight.escape_statistics(air, alarmed)
            clear   = output.quiet
            if previous is None or not array_equal(previous.channels, clear.channels):
                baseline = Flight.flown(clear, composite, plan)
                previous = clear
            quiet   = baseline.escape_statistics(air, alarmed)
            thermal = Flight.flown(
                air,
                replace(composite, escape=Escape()),
                plan
            ).escape_statistics(air, alarmed)
            trials.append(
                concat(
                    [fire, quiet, thermal, fire - quiet, fire - thermal],
                    DataArray(
                        ["fire", "quiet", "thermal", "fire_quiet", "fire_thermal"],
                        dims = "condition"
                    )
                )
            )

        table  = concat(trials, DataArray(list(self.approaches_m_s), dims="speed_m_s"))
        change = table.sel(condition="fire_thermal", drop=True)
        return table.assign(
            turn_favored = (change.excess_k < 0) & (change.end_radius_m <= 0)
        )

    def flown(
        self,
        composite     : Composite,
        plan          : Plan,
        *,
        follow_launch : bool = False
    ) -> DataTree:
        """
        Flies each size through still air, first over a pilot flight whose
        heading autocorrelation and neighbor rearrangement times set the
        run's length, then over every seed with `composite`, and then with
        its speed slot holding each drone at the cruise speed. A caller
        supplying a composite keeps its band height. The sweep step sets
        `follow_launch` where the settings leave that height unset, so each
        size's band follows its own launch.

        Returns:
            The still-air statistics of each size's flight under the size,
            beside the control's under `CONTROL`, each flight's length and
            the pilot's two relaxation times kept as the size's attributes.
        """
        air   = Air.still()
        nodes = {}
        for size in self.sizes:
            sized = plan.changed(drones=size, seeds=self.seeds)
            held  = composite
            if follow_launch:
                held = replace(
                    composite,
                    roost = replace(composite.roost, height_m=sized.height_m)
                )
            fixed = replace(held, speed=replace(held.speed, fixed=True))
            pilot = Flight.flown(
                air,
                held,
                sized.changed(duration_s=self.pilot_s, seeds=self.pilot_seeds)
            )
            times = {
                "autocorrelation_s" : measured_mean(pilot.autocorrelation_s),
                "rearrangement_s"   : measured_mean(pilot.rearrangement_s)
            }
            run = sized.changed(
                duration_s = sized.settled_s
                + min(
                    max(
                        self.spans * max(filter(isfinite, times.values()), default=0.0),
                        self.pilot_s
                    ),
                    self.longest_s
                )
            )
            nodes[str(size)] = Flight.flown(
                air,
                held,
                run
            ).still_statistics.assign_attrs(
                drones     = size,
                duration_s = run.duration_s,
                **times
            )
            nodes[f"{size}/{CONTROL}"] = Flight.flown(air, fixed, run).still_statistics

        return DataTree.from_dict(nodes)

    @staticmethod
    def sized(tree: DataTree, flight: str | None = None) -> dict[int, Dataset]:
        """
        Reads each size's statistics out of a tree `flown` returns, by size
        in ascending order, the composite's by default, or the child's that
        `flight` names under each size, keeping each size's attributes.
        """
        return dict(
            sorted(
                (
                    int(node.attrs["drones"]),
                    (node[flight] if flight else node).to_dataset()
                )
                for node in tree.children.values()
            )
        )

    @staticmethod
    def slopes(tree: DataTree) -> Dataset:
        """
        Fits each statistic of the composite's flights against the size
        on logarithmic axes, across every seed of every size, through
        `linregress`, leaving out a seed whose statistic is `nan`.

        Returns:
            The slope and its standard error by statistic, for each
            statistic positive wherever it is measured and measured at two
            sizes or more.
        """
        tables = Sweep.sized(tree)
        points = {
            name: [
                (size, value)
                for size, table in tables.items()
                for value in table[name].values
                if isfinite(value)
            ]
            for name, variable in next(iter(tables.values())).data_vars.items()
            if variable.dims == ("seed",)
        }
        fits = {
            name: linregress(*log(asarray(pairs)).T)
            for name, pairs in points.items()
            if len({size for size, _ in pairs}) > 1 and (asarray(pairs) > 0).all()
        }
        return Dataset(
            {
                "error" : ("statistic", [fit.stderr for fit in fits.values()]),
                "slope" : ("statistic", [fit.slope for fit in fits.values()])
            },
            coords = {"statistic": list(fits)}
        )


def measured_mean(times: ndarray) -> float:
    """
    Averages the pilot's finite times, leaving an undefined estimate where
    no seed measures one.
    """
    finite = times[isfinite(times)]
    return float(finite.mean()) if finite.size else nan
