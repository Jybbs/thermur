"""
Holds `Trial`, one open slot's candidates flown against its reference over
one set of seeds, keeping each candidate only where its measurements favor
it, `Measure`, one measurement of a trial, which the `*_trial` steps read,
`compared`, which sets one candidate's scores against the reference's in
exact arithmetic for the trial's verdict, and `summarized`, the mean across
seeds and its standard error that the rules page's figures and charts read.
"""

from dataclasses import replace
from fractions   import Fraction
from math        import inf
from numpy       import isfinite, ndarray, sqrt
from pydantic    import BaseModel, InstanceOf
from statistics  import mean, variance
from typing      import Self
from xarray      import DataArray, Dataset, apply_ufunc, concat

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
from thermur.metrics.norms       import Norms
from thermur.metrics.schemas     import Plan
from thermur.pipeline.settings   import Settings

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
    across every condition, which `goal` then reads as a flatness. A seed
    with no reading under any one condition has no spread.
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
    own mean, its standard deviation. About the polarization `Norms`
    declares, the departure grows with the polarization's distance from a
    starling flock's order at each condition as well as with its spread,
    after Ginelli and Chaté's comparison of order across densities within
    the ordered phase
    (https://doi.org/10.1103/PhysRevLett.105.168103).
    """

    def score(self, table: Dataset) -> DataArray:
        """
        Reads the measurement from a trial's `table` so a larger value is
        favored, by candidate and seed.
        """
        values = table[self.statistic].where(isfinite)
        if self.condition is None:
            picked = (
                values.std("condition", skipna=False) if self.level is None
                else sqrt(
                    ((values - self.level) ** 2).mean("condition", skipna=False)
                )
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

    def described(self, settings: Settings) -> dict[str, object]:
        """
        Lays out what the trial flies under as JSON values, meaning every
        value `settings` holds beside the trial's candidates, controls,
        conditions, flock size, and flight lengths.

        Returns:
            The `settings` and the `trial`, leaving out the measures, which
            read a flight once it has flown. Each candidate and control
            carries the fields of its own class, rather than those of
            `Component` alone.
        """
        return {
            "settings" : settings.model_dump(mode="json"),
            "trial"    : self.model_dump(
                exclude          = {"measures"},
                mode             = "json",
                serialize_as_any = True
            )
        }

    def favored(self, table: Dataset) -> DataArray:
        """
        Keeps each candidate no measure leaves worse than the reference
        and at least one leaves better, each difference compared with the
        standard error of the two means across seeds as `compared` reads
        it, in exact arithmetic over the scores. A difference equal to
        that error leaves the candidate neither better nor worse. Where the
        reference has no reading, no candidate is left worse, and one with
        a sample error wins. A single reading supplies no sample error,
        so where the reference has a reading, a score with fewer than two
        readings on either side cannot show that a candidate is no worse,
        and the candidate fails.

        Args:
            table: The statistics of every flight, by candidate, condition,
                   and seed.

        Returns:
            Whether each candidate is favored, by candidate.
        """
        scores = concat([measure.score(table) for measure in self.measures], "measure")
        sides  = apply_ufunc(
            compared,
            scores,
            scores.sel(candidate=REFERENCE, drop=True),
            input_core_dims = [["seed"], ["seed"]],
            output_dtypes   = [int],
            vectorize       = True
        )
        return (
            (sides >= 0).all("measure")
            & (sides > 0).any("measure")
            & table.candidate.isin(list(self.candidates))
        )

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
        Each measure of polarization is favored nearest the figure `Norms`
        declares for starling flocks.
        """
        polarization = Norms.shipped()["polarization"].figure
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
                    Measure(level=polarization, statistic="polarization"),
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
                        goal      = polarization,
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
                            goal      = polarization,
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
                    Measure(condition=size, goal=polarization, statistic="polarization")
                    for size in SIZES
                ),
                slot = "speed"
            )
        ]


def compared(candidate: ndarray, reference: ndarray) -> int:
    """
    Compares the mean of one candidate's scores across seeds with the mean
    of the reference's, against the combined standard error of the two
    means, the root of the sum of their squared standard errors. Each finite
    score is read as the exact fraction its floating-point value holds, at
    single or double precision, and the squared difference is set against
    the squared error, so no step rounds and a difference equal to the error
    is neither past it nor short of it.

    Args:
        candidate: The candidate's score at each seed.
        reference: The reference's score at each seed.

    Returns:
        `1` where the candidate is ahead by more than the error, or where
        the reference has no finite score and the candidate has two or
        more. `-1` where it is behind by more than the error, or where the
        reference has a finite score and either side has fewer than two.
        `0` otherwise.
    """
    tried, base = (
        [Fraction(score) for score in scores[isfinite(scores)].tolist()]
        for scores in (candidate, reference)
    )
    if not base:
        return int(len(tried) > 1)

    if min(len(tried), len(base)) < 2:
        return -1

    gain = mean(tried) - mean(base)
    if gain**2 <= variance(tried) / len(tried) + variance(base) / len(base):
        return 0

    return 1 if gain > 0 else -1


def summarized(values: DataArray) -> Dataset:
    """
    Reads the mean of `values` across seeds beside the standard error of
    that mean, the deviation across seeds taken with one degree of freedom
    removed.

    Returns:
        The `mean`, the `error`, and the count of finite `seeds`, over every
        dimension of `values` but `seed`. The error is `nan` where fewer
        than two seeds are finite.
    """
    finite = values.where(isfinite)
    seeds  = finite.count("seed")
    return Dataset(
        {
            "error" : finite.std("seed", ddof=1) / sqrt(seeds),
            "mean"  : finite.mean("seed"),
            "seeds" : seeds
        }
    )
