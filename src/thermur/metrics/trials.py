"""
Holds `Trial`, one open slot's candidates flown against its reference over
one set of seeds, keeping each candidate only where its measurements favor
it, `Measure`, one measurement of a trial, which the `*_trial` steps read,
and `summarized`, the mean across seeds and its standard error that both the
trial and the rules page's charts read.
"""

from dataclasses import replace
from functools   import cache
from math        import inf
from numpy       import isfinite, sqrt
from pydantic    import BaseModel, InstanceOf
from typing      import Self
from xarray      import DataArray, Dataset, concat

from thermur.controller.components import (
    Anisotropic,
    Centroid,
    Conserved,
    Constant,
    Cruise,
    Delayed,
    Elastic,
    Fitted,
    InertialSpin,
    Intrinsic,
    Marginal,
    Metric,
    Nonmutual,
    Overdamped,
    Persistent,
    Projection,
    Quartic,
    Salient,
    Vectorial,
    Weighted
)
from thermur.controller.schemas  import Component, Composite
from thermur.environment.air     import Air
from thermur.environment.schemas import Count
from thermur.metrics.flight      import Flight
from thermur.metrics.schemas     import Plan

POLARIZATION = 0.96
"""
The polarization measured on starling flocks, which a flight is favored
nearest to.
"""

REFERENCE = "reference"
"""
The name of the composite the settings hold, which every candidate is
measured against.
"""

SIZES = {"large": {"drones": 200}, "middle": {"drones": 100}, "small": {"drones": 30}}
"""
The flock sizes the cohesion, noise, and speed trials fly, as changes to the
plan by the condition's name.
"""


class Measure(BaseModel, extra="forbid", frozen=True, use_attribute_docstrings=True):
    """
    One statistic of a trial and the value that favors a candidate.
    """

    statistic: str
    """
    The name of the variable of `Flight.statistics`.
    """

    condition: str | None = None
    """
    The condition the statistic reads, or `None` for its spread about `level`
    across every condition, which `goal` then reads as a flatness.
    """

    goal: float = 0.0
    """
    The value the statistic is favored nearest to, or positive or negative
    infinity where a larger or a smaller value is favored.
    """

    level: float | None = None
    """
    The value a flatness reads its spread about, as the root-mean-square
    departure from it across every condition, or `None` for the statistic's
    own mean, its standard deviation. About `POLARIZATION`, the departure
    grows with the polarization's distance from a starling flock's order at
    each condition as well as with its spread, after Ginelli and Chaté's
    comparison of order across densities within the ordered phase
    (https://doi.org/10.1103/PhysRevLett.105.168103).
    """

    def score(self, table: Dataset) -> DataArray:
        """
        Reads the measurement from a trial's `table` so a larger value is
        favored, by candidate and seed.
        """
        values = table[self.statistic]
        if self.condition is None:
            picked = (
                values.std("condition") if self.level is None
                else sqrt(((values - self.level) ** 2).mean("condition"))
            )
        else:
            picked = values.sel(condition=self.condition, drop=True)

        means = picked.mean(
            [dim for dim in picked.dims if dim not in ("candidate", "seed")]
        )
        if abs(self.goal) == inf:
            return means if self.goal > 0 else -means

        return -abs(means - self.goal)


class Trial(BaseModel, extra="forbid", frozen=True, use_attribute_docstrings=True):
    """
    One open slot of the controller, its candidates, the conditions each
    flies under as changes to the plan, and the measurements choosing among
    them.
    """

    candidates: dict[str, InstanceOf[Component]]
    """
    Each candidate for the slot, by name.
    """

    conditions: dict[str, dict[str, int | float]]
    """
    The changes each condition makes to the plan, by the condition's name.
    """

    measures: tuple[Measure, ...]
    """
    The measurements deciding whether a candidate is favored.
    """

    slot: str
    """
    The name of the slot.
    """

    controls: dict[str, dict[str, InstanceOf[Component]]] = {}
    """
    The slots each control changes, by the control's name, reported beside the
    candidates and never kept.
    """

    drones: Count = SIZES["middle"]["drones"]
    """
    The size of the flock each flight of the trial flies where its condition
    sets none, by default the middle of `SIZES`.
    """

    duration_s: float = 60.0
    """
    The length of each flight of the trial, in seconds.
    """

    replay_s: float = 10.0
    """
    The length of the flight each composite flies once for the models to
    rank, in seconds.
    """

    @property
    def name(self) -> str:
        """
        Names the Hamilton step flying the trial.
        """
        return f"{self.slot}_trial"

    @classmethod
    def compare_launches(
        cls,
        air           : Air,
        composite     : Composite,
        plan          : Plan,
        *,
        follow_launch : bool
    ) -> Dataset:
        """
        Compares the uniform launch with the Gaussian reference over the
        listed trials' conditions, flying each distinct plan once per draw.
        The two launches share their seeds, the controller, and the air.
        Only turn reach stays outside the joint verdict.

        Raises:
            ValueError: Where the plan reuses the selection seed or supplies
                        other than eight launches.
        """
        if plan.seeds != 8 or plan.seed == Plan().seed:
            raise ValueError("The launch comparison needs eight seeds from a new seed")

        @cache
        def paired(run: Plan) -> Dataset:
            """
            Flies both launches at one condition, following its height
            unless the settings hold the band at a fixed height.
            """
            held = composite
            if follow_launch:
                held = replace(held, roost=replace(held.roost, height_m=run.height_m))
            return concat(
                [
                    Flight.flown(air, held, run.changed(uniform=uniform)).statistics
                    for uniform in (False, True)
                ],
                DataArray([REFERENCE, "uniform"], dims="candidate")
            )

        scores  = {}
        reaches = {}
        for trial in cls.listed():
            base  = plan.changed(drones=trial.drones, duration_s=trial.duration_s)
            names = sorted({measure.statistic for measure in trial.measures})
            table = concat(
                [paired(
                    base.changed(**changes)
                )[names] for changes in trial.conditions.values()],
                DataArray(list(trial.conditions), dims="condition")
            )
            for measure in trial.measures:
                condition = measure.condition
                if measure.statistic == "turn_reach":
                    angle          = trial.conditions[condition]["turn_deg"]
                    reaches[angle] = table.turn_reach.sel(
                        condition = condition,
                        drop      = True
                    )
                else:
                    label = f"{trial.slot}.{measure.statistic}.{condition or 'spread'}"
                    scores[label] = measure.score(table)

        reach = concat(
            list(reaches.values()),
            DataArray(list(reaches), dims="turn_deg")
        )
        means  = reach.mean("seed", skipna=False)
        result = compared(
            scores = concat(
                list(scores.values()),
                DataArray(list(scores), dims="measure")
            )
        )
        return result.assign(
            turn_reach         = means,
            turn_reach_by_seed = reach,
            under_one_percent  = (means < 0.01).all()
        )

    def composites(
        self,
        composite  : Composite,
        similarity : float
    ) -> dict[str, Composite]:
        """
        Lays out each composite the trial flies by name, the reference
        first, then each candidate in the slot, then each control, each
        candidate and control scaled from a starling flock by `similarity`
        as `Composite.from_settings` scales the reference.
        """
        return {
            REFERENCE: composite,
            **{
                name: replace(composite, **{self.slot: candidate.scaled(similarity)})
                for name, candidate in self.candidates.items()
            },
            **{
                name: replace(
                    composite,
                    **{slot: held.scaled(similarity) for slot, held in slots.items()}
                )
                for name, slots in self.controls.items()
            }
        }

    def favored(self, table: Dataset) -> DataArray:
        """
        Keeps each candidate no measure leaves worse than the reference
        and at least one leaves better, each difference compared with the
        standard error of the two means across seeds.

        Args:
            table: The statistics of every flight, by candidate, condition,
                   and seed.

        Returns:
            Whether each candidate is favored, by candidate.
        """
        scores = concat([measure.score(table) for measure in self.measures], "measure")
        return compared(scores).favored & table.candidate.isin(list(self.candidates))

    def flown(
        self,
        air           : Air,
        composite     : Composite,
        plan          : Plan,
        *,
        follow_launch : bool = False
    ) -> Dataset:
        """
        Flies every composite under every condition over one set of seeds,
        then replays one short flight of each through each composite's
        drift, which shows whether likelihood ranking and force inference
        tell the composites apart on flights whose true composite is known.
        Where `follow_launch` is set, the band follows each condition's
        launch height and the trial's own height for the replay.

        Returns:
            The statistics by candidate, condition, and seed, beside `favored`
            and the `log_likelihood` and `coefficient` of each model on each
            candidate's flight.
        """
        def centered(item: Composite, run: Plan) -> Composite:
            """
            Centers the band on the launch unless its height was set.
            """
            if not follow_launch:
                return item
            return replace(item, roost=replace(item.roost, height_m=run.height_m))

        long  = plan.changed(drones=self.drones, duration_s=self.duration_s)
        short = long.changed(
            duration_s  = self.replay_s,
            frame_every = 1,
            seeds       = 1,
            settled_s   = 0.0
        )
        runs       = [long.changed(**changes) for changes in self.conditions.values()]
        composites = {
            name: centered(item, short)
            for name, item in self.composites(composite, plan.similarity).items()
        }
        table = concat(
            [
                concat(
                    [
                        Flight.flown(air, centered(item, run), run).statistics
                        for run in runs
                    ],
                    DataArray(list(self.conditions), dims="condition")
                ).assign(
                    **(
                        Flight.flown(air, item, short)
                              .likelihoods(air, composites).data_vars
                    )
                )
                for item in composites.values()
            ],
            DataArray(list(composites), dims="candidate")
        )
        return table.assign(favored=self.favored(table))

    @classmethod
    def listed(cls) -> list[Self]:
        """
        Lists each open slot's trial, flying the coupling's metric rule with
        its onset below any excess, so the rule reads metric from launch,
        and each cohesion candidate at the reference flock's spacing.
        """
        return [
            cls(
                candidates = {
                    "centroid"   : Centroid(),
                    "elastic"    : Elastic(),
                    "fitted"     : Fitted(),
                    "projection" : Projection()
                },
                conditions = SIZES,
                controls   = {"uncoupled": {"coupling": Constant(coupling_per_s=0.0)}},
                measures   = (
                    Measure(statistic="spacing_m"),
                    Measure(condition="middle", goal=inf, statistic="border_density"),
                    Measure(condition="middle", goal=inf, statistic="peak_height"),
                    Measure(condition="small", goal=1.0, statistic="fragments"),
                    Measure(condition="middle", goal=1.0, statistic="giant_fraction"),
                    Measure(condition="middle", goal=0.31, statistic="sky_visibility")
                ),
                slot = "cohesion"
            ),
            cls(
                candidates = {
                    "anisotropic" : Anisotropic(),
                    "metric"      : Metric(onset_k=-1.0),
                    "salient"     : Salient(),
                    "weighted"    : Weighted()
                },
                conditions = {
                    "dense"  : {"spacing_m": 10.0},
                    "middle" : {"spacing_m": 15.0},
                    "sparse" : {"spacing_m": 25.0}
                },
                measures = (
                    Measure(level=POLARIZATION, statistic="polarization"),
                    Measure(statistic="alignment_by_rank")
                ),
                slot = "coupling"
            ),
            cls(
                candidates = {
                    "conserved"  : Conserved(),
                    "delayed"    : Delayed(),
                    "inertial"   : InertialSpin(),
                    "nonmutual"  : Nonmutual(),
                    "overdamped" : Overdamped(),
                    "quartic"    : Quartic()
                },
                controls   = {"salient": {"coupling": Salient()}},
                conditions = {
                    "large"       : {"frame_every": 5, "turn_deg": 90.0},
                    "small"       : {"frame_every": 5, "turn_deg": 20.0},
                    "spontaneous" : {}
                },
                measures = (
                    Measure(condition="small", goal=1.0, statistic="turn_reach"),
                    Measure(condition="large", goal=1.0, statistic="turn_reach"),
                    Measure(condition="small", goal=inf, statistic="turn_speed_m_s"),
                    Measure(condition="large", goal=inf, statistic="turn_speed_m_s"),
                    Measure(condition="large", goal=0.0, statistic="equal_radius_cv"),
                    Measure(condition="spontaneous", statistic="spectral_peak_hz"),
                    Measure(
                        condition = "spontaneous",
                        goal      = POLARIZATION,
                        statistic = "polarization"
                    )
                ),
                slot = "heading"
            ),
            cls(
                candidates = {
                    "intrinsic"  : Intrinsic(),
                    "persistent" : Persistent(),
                    "vectorial"  : Vectorial()
                },
                conditions = SIZES,
                measures   = (
                    *(
                        Measure(
                            condition = size,
                            goal      = POLARIZATION,
                            statistic = "polarization"
                        )
                        for size in SIZES
                    ),
                    Measure(condition="middle", goal=inf, statistic="turn_rate_per_s")
                ),
                slot = "noise"
            ),
            cls(
                candidates = {"marginal": Marginal()},
                conditions = SIZES,
                controls   = {"fixed": {"speed": Cruise(fixed=True)}},
                measures   = tuple(
                    Measure(condition=size, goal=POLARIZATION, statistic="polarization")
                    for size in SIZES
                ),
                slot = "speed"
            )
        ]


def compared(scores: DataArray) -> Dataset:
    """
    Compares scores with the reference by the combined standard error,
    keeping a candidate with at least one gain and no loss beyond it.
    """
    summary   = summarized(scores)
    error     = summary["error"]
    margin    = sqrt(error**2 + error.sel(candidate=REFERENCE) ** 2)
    mean      = summary["mean"]
    reference = mean.sel(candidate=REFERENCE)
    gain      = mean - reference
    not_worse = (
        (gain >= -margin)
        | isfinite(mean) & ~isfinite(reference)
        | ~isfinite(mean) & ~isfinite(reference)
    )
    better = (gain > margin) | isfinite(mean) & ~isfinite(reference)
    return summary.assign(
        favored = not_worse.all("measure") & better.any("measure"),
        gain    = gain,
        margin  = margin,
        score   = scores
    )


def summarized(values: DataArray) -> Dataset:
    """
    Reads the mean of `values` across seeds beside the standard error of
    that mean.

    Returns:
        The `mean` and the `error`, over every dimension of `values` but
        `seed`.
    """
    return Dataset(
        {
            "error" : values.std("seed") / sqrt(values.count("seed")),
            "mean"  : values.mean("seed")
        }
    )
