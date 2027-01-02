"""
Holds `Sweep`, the flock flown through still air at each of several sizes
over one set of seeds, beside the same flock with its speed slot commanding
each drone the cruise speed, which the `sweep` step reads, and the slope of
each statistic against the size on logarithmic axes.
"""

from dataclasses import replace
from numpy       import asarray, isfinite, log, nan
from pydantic    import BaseModel
from scipy.stats import linregress
from xarray      import DataTree, Dataset

from thermur.controller.schemas  import Composite
from thermur.environment.air     import Air
from thermur.environment.schemas import Count, Positive
from thermur.metrics.flight      import Flight
from thermur.metrics.schemas     import Plan

CONTROL = "fixed"
"""
The name of the child under each size holding the flight whose speed slot
commands each drone the cruise speed.
"""


class Sweep(BaseModel, extra="forbid", frozen=True, use_attribute_docstrings=True):
    """
    The sizes, the seeds, and the run length of a sweep through still air,
    each size's run long enough to span `spans` of the slower of the two
    relaxation times a short pilot flight of that size shows.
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
        its speed slot commanding each drone the cruise speed. A caller
        supplying a composite keeps its band height. The sweep step sets
        `follow_launch` where the settings leave that height unset, so each
        size's band follows its own launch.

        Returns:
            The still-air statistics of each size's flight under the size,
            beside the control's under `CONTROL`, each flight's length and
            the pilot's two relaxation times and their contributing counts
            kept as the size's attributes, and what `settings` gathers kept
            as the tree's.
        """
        air   = Air.still()
        nodes = {"/": Dataset(attrs=self.settings(composite, plan))}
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
            times  = {}
            counts = {}
            for name, values in (
                ("autocorrelation", pilot.autocorrelation_s),
                ("rearrangement", pilot.rearrangement_s)
            ):
                finite             = values[isfinite(values)]
                times[f"{name}_s"] = float(finite.mean()) if finite.size else nan
                counts[f"{name}_seeds"] = finite.size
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
                **counts,
                **times
            )
            nodes[f"{size}/{CONTROL}"] = Flight.flown(air, fixed, run).still_statistics

        return DataTree.from_dict(nodes)

    def settings(self, composite: Composite, plan: Plan) -> dict[str, float]:
        """
        Gathers the settings a sweep of `composite` under `plan` shares
        across its sizes, meaning each field setting the pilot's and the
        run's length, the settling, the launch spacing and the scale of the
        α-shape each border is read from, the neighbors the rearrangement
        time and the anisotropy read, and the radio's range.
        """
        return self.model_dump(exclude={"seeds", "sizes"}) | {
            "alpha_m"   : plan.alpha_m,
            "neighbors" : plan.neighbors,
            "range_m"   : composite.radio.range_m,
            "settled_s" : plan.settled_s,
            "spacing_m" : plan.spacing_m
        }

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
