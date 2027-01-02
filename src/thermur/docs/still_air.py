"""
Holds `StillAir`, the validated record of
`docs/.vitepress/lib/measured/still-air.json` that `mise measure` writes
from a sweep, beside the region renderers `mise render` calls to write the
scaling table, run summary, anisotropy readings, each result paragraph, the
reading against a critical point, and the reach of the sweep on The Flock in
Still Air.
"""

from collections.abc import Iterable, Sequence
from decimal         import Decimal
from hashlib         import sha256
from itertools       import pairwise
from json            import dumps
from math            import hypot
from pydantic        import BaseModel, NonNegativeInt, model_validator
from typing          import Self

from thermur.controller.schemas  import Radio
from thermur.docs.measured       import STILL_AIR
from thermur.docs.pages          import markdown_table
from thermur.environment.schemas import Count, NonNegative, Positive
from thermur.metrics.norms       import Norm
from thermur.metrics.schemas     import Plan
from thermur.metrics.sweep       import CONTROL, Sweep
from thermur.repo.schemas        import Document

SCALED_STATISTICS: tuple[str, ...] = (
    "polarization", "speed_correlation_ratio", "aspect_ratio", "middle_aspect_ratio",
    "wave_speed_m_s", "spacing_m", "border_density"
)
"""
The normed statistics laid out in the still-air scaling table, in row order.
"""

STATISTIC_LABELS: dict[str, str] = {
    "aspect_ratio"            : "aspect ratio",
    "autocorrelation_s"       : "heading autocorrelation time",
    "border_density"          : "border density",
    "connected"               : "radio connectivity",
    "extent_m"                : "extent",
    "group_speed_m_s"         : "group speed",
    "middle_aspect_ratio"     : "middle aspect ratio",
    "polarization"            : "polarization",
    "rearrangement_s"         : "rearrangement time",
    "spacing_m"               : "spacing",
    "speed_correlation_m"     : "speed correlation length",
    "speed_correlation_ratio" : "speed correlation length over extent",
    "wave_speed_m_s"          : "turning wave speed"
}
"""
Plain-prose labels for the statistics recorded in a still-air sweep.
"""


class SweepRecord(
    BaseModel,
    allow_inf_nan=False,
    extra="forbid",
    frozen=True,
    use_attribute_docstrings=True
):
    """
    Requires finite numbers for every recorded field of a sweep.
    """


class RankSample(SweepRecord):
    """
    One flight's anisotropy readings across neighbor ranks at one flock
    size, beside its first crossing of one third.
    """

    above: bool | None = None
    """
    Whether the nearest rank's unrounded mean exceeds one third, or `None`
    when the nearest rank is unread.
    """

    error: tuple[NonNegative | None, ...] = ()
    """
    The standard error at each neighbor rank, or `None` where unavailable.
    """

    mean: tuple[float | None, ...] = ()
    """
    The mean anisotropy factor at each neighbor rank, or `None` where unread.
    """

    rank: float | None = None
    """
    The interpolated rank where the mean first falls to one third, or `None`
    where no crossing occurs.
    """

    seeds: tuple[NonNegativeInt, ...] = ()
    """
    The count of contributing seeds at each neighbor rank.
    """

    @model_validator(mode="after")
    def aligned(self) -> Self:
        """
        Holds `error`, `mean`, and `seeds` to one reading at each neighbor
        rank.

        Raises:
            ValueError: Where the three differ in length.
        """
        if len({len(self.error), len(self.mean), len(self.seeds)}) > 1:
            raise ValueError(
                "A sample's means, standard errors, and seed counts number "
                f"{len(self.mean)}, {len(self.error)}, and {len(self.seeds)}, "
                "where each rank takes one of each"
            )

        return self

    def shortfall(self, launched: int) -> str:
        """
        Names how the sample falls short of averaging the `launched` seeds
        of its run at every rank, as the fewest seeds a rank counts where
        fewer and as an unread rank where one carries no mean.

        Returns:
            The shortfall's phrase, or an empty string where every rank
            averages every seed or the sample reads no rank.
        """
        if self.seeds and min(self.seeds) < launched:
            return f"as few as {min(self.seeds)}"

        return "a rank unread" if None in self.mean else ""


class SpeedTrend(SweepRecord):
    """
    The Spearman rank correlation of group speed with flock size across
    every flight of the sweep.
    """

    p: float | None
    """
    The two-sided p-value of the rank correlation.
    """

    rho: float | None
    """
    The Spearman rank correlation coefficient.
    """


class SweepPoint(SweepRecord):
    """
    One flock size's measured mean, standard error, and contributing seed
    count for one statistic of a sweep.
    """

    size: int
    """
    The flock size in drones.
    """

    error: NonNegative | None = None
    """
    The standard error across contributing seeds, or `None` when fewer than
    two seeds measured the statistic.
    """

    mean: float | None = None
    """
    The mean across contributing seeds, or `None` when no seed measured it.
    """

    seeds: NonNegativeInt | None = None
    """
    The count of seeds contributing to `mean`, or `None` for a sweep saved
    before per-mean seed counts were recorded.
    """

    def shortfall(self, launched: int) -> str:
        """
        Names how the point falls short of averaging the `launched` seeds of
        its run, as the seeds it counts where fewer and as `unread` where it
        carries no mean.

        Returns:
            The shortfall's phrase, or an empty string where the point
            averages every seed.
        """
        if self.seeds is not None and self.seeds < launched:
            return str(self.seeds)

        return "unread" if self.mean is None else ""


class SweepRun(SweepRecord):
    """
    The run length, pilot relaxation times, and launched seed count recorded
    for one flock size of a sweep.
    """

    duration_s: float
    """
    The total length of each flight at this size, in seconds.
    """

    autocorrelation_s: float | None = None
    """
    The pilot flight's mean heading autocorrelation time, in seconds.
    """

    autocorrelation_seeds: NonNegativeInt | None = None
    """
    The pilot seeds with a finite heading autocorrelation time.
    """

    rearrangement_s: float | None = None
    """
    The pilot flight's mean neighbor rearrangement time, in seconds.
    """

    rearrangement_seeds: NonNegativeInt | None = None
    """
    The pilot seeds with a finite neighbor rearrangement time.
    """

    seeds: Count | None = None
    """
    The count of seeds flown at this size, or `None` for a sweep saved before
    run seed counts were recorded.
    """

    @property
    def pilot_slower_s(self) -> float | None:
        """
        Takes the slower of the two pilot relaxation times, or `None` when
        neither was measured.
        """
        times = [
            value
            for value in (self.autocorrelation_s, self.rearrangement_s)
            if value is not None
        ]
        return max(times) if times else None


class SweepSettings(SweepRecord):
    """
    The settings a sweep flew under that its run summary and its border's
    reading are worked out from.
    """

    longest_s: Positive
    """
    The longest run past the settling a size flew, in seconds.
    """

    settled_s: NonNegative
    """
    The start of each flight a statistic leaves out, in seconds.
    """

    spacing_m: Positive
    """
    The launch cloud's cube root of the volume per drone, in meters.
    """

    spans: Positive
    """
    The relaxation times a run was set to span past the settling.
    """

    alpha_m: Positive | None = None
    """
    The scale of the α-shape each border density is read from, in meters,
    or `None` for a sweep saved before it was recorded.
    """

    neighbors: Count | None = None
    """
    The nearest neighbors of each drone the rearrangement time and the
    anisotropy read, or `None` for a sweep saved before they were recorded.
    """

    pilot_s: Positive | None = None
    """
    The duration of each pilot flight, in seconds, where recorded.
    """

    pilot_seeds: Count | None = None
    """
    The launches of each pilot flight, where recorded.
    """

    range_m: Positive | None = None
    """
    The radio's range, within which two drones fly in one radio group, in
    meters, or `None` for a sweep saved before it was recorded.
    """

    @classmethod
    def from_defaults(cls, spacing_m: float | None = None) -> Self:
        """
        Builds the settings `Sweep`, `Plan`, and `Radio` default to, which
        stand in for those of a sweep that recorded none, the plan taking
        `spacing_m` as its launch spacing where one is given, so the scale
        of the α-shape follows the spacing a sweep recorded.
        """
        plan  = Plan() if spacing_m is None else Plan(spacing_m=spacing_m)
        sweep = Sweep()
        return cls(
            alpha_m   = plan.alpha_m,
            longest_s = sweep.longest_s,
            neighbors = plan.neighbors,
            range_m   = Radio().range_m,
            settled_s = plan.settled_s,
            spacing_m = plan.spacing_m,
            spans     = sweep.spans
        )


class SweepSlope(SweepRecord):
    """
    One statistic's log-log slope against flock size beside its standard
    error.
    """

    error: NonNegative | None
    """
    The standard error of `slope`, or `None` where the fit supplies none.
    """

    slope: float
    """
    The fitted log-log slope against flock size.
    """

    @property
    def reading(self) -> str:
        """
        Gives the slope with its standard error when the fit supplies one.
        """
        error = "" if self.error is None else f" \\pm {self.error:.2f}"
        return f"$`{self.slope:.2f}{error}`$"


class RankPair(SweepRecord):
    """
    The flock's anisotropy readings at one flock size beside those of the
    uniform null drawn inside the same border.
    """

    neighbor: RankSample
    """
    The readings of the flock's own neighbors.
    """

    uniform: RankSample
    """
    The readings of the uniform null.
    """

    @property
    def titled(self) -> tuple[tuple[str, RankSample], ...]:
        """
        Pairs each sample with the possessive a sentence names it by, the
        flock's first.
        """
        return ("flock's", self.neighbor), ("uniform null's", self.uniform)


class StillAir(
    Document,
    allow_inf_nan = False,
    extra         = "forbid",
    title         = str(STILL_AIR)
):
    """
    The measured still-air sweep `mise measure` writes into
    `still-air.json`, rendering each generated table and result paragraph on
    The Flock in Still Air directly from its fields.
    """

    anisotropy: dict[str, dict[str, RankPair]] = {}
    """
    Neighbor anisotropy readings by flight and flock size, the flock's
    beside the uniform null's.
    """

    norms: dict[str, Norm] = {}
    """
    The reference norms carried beside the sweep, by statistic name.
    """

    runs: dict[str, SweepRun] = {}
    """
    Each size's run metadata, keyed by size as a decimal string.
    """

    settings: SweepSettings | None = None
    """
    The settings the sweep flew under, or `None` for a sweep saved before
    they were recorded.
    """

    sizes: tuple[int, ...] = ()
    """
    The flock sizes flown in the sweep, in ascending order.
    """

    slopes: dict[str, SweepSlope] = {}
    """
    Each statistic's log-log slope against flock size, by statistic name.
    """

    speed_by_size: SpeedTrend | None = None
    """
    The Spearman rank correlation of group speed with flock size, or `None`
    where the sweep's flights leave it undefined.
    """

    statistics: dict[str, dict[str, tuple[SweepPoint, ...]]] = {}
    """
    Each statistic's summary points by flight (`flocking` or `fixed`) and
    flock size.
    """

    @property
    def alignment(self) -> str:
        """
        Summarizes the flock's polarization across sizes beside the starling
        norm and the control.
        """
        flocking = self.measured("polarization")
        norm     = self.norms.get("polarization")
        if not flocking or norm is None:
            return "This sweep recorded no polarization measurements."

        norm_text = (
            f"$`{norm.figure:g} \\pm {norm.spread:g}`$"
            if norm.spread is not None
            else f"$`{norm.figure:g}`$"
        )
        low, high = norm.bounds
        means     = [point.mean for point in flocking]
        scope     = self.covered(flocking)
        if self.beneath("polarization"):
            relation = f"below the starlings' {norm_text} at {scope}"
        elif all(value > high for value in means):
            relation = f"above the starlings' {norm_text} at {scope}"
        elif all(low <= value <= high for value in means):
            relation = f"within the starlings' {norm_text} at {scope}"
        else:
            inside = [
                f"{point.size:,}"
                for point in flocking
                if low <= point.mean <= high
            ]
            relation = (
                f"within the starlings' {norm_text} at {oxford(inside)} drones"
                if inside
                else f"straddling the starlings' {norm_text} across sizes"
            )

        first, last = flocking[0], flocking[-1]
        if len(flocking) == 1:
            lead = (
                f"The flock holds a polarization of {first.mean:.2f} at "
                f"{first.size:,} drones, {relation}."
            )
        elif (
            (verb := shift_verb(first.mean, last.mean)) == "holds"
            and not steady(flocking)
        ):
            lead = (
                "The flock's polarization ranges from "
                f"{rounded_span(min(means), max(means))} "
                f"across sizes, {relation}."
            )
        elif verb == "holds":
            lead = (
                f"The flock holds a polarization of {first.mean:.2f} from "
                f"{first.size:,} to {last.size:,} drones, {relation}."
            )
        else:
            lead = (
                f"The flock holds a polarization of {first.mean:.2f} at "
                f"{first.size:,} drones and {verb} to {last.mean:.2f} at "
                f"{last.size:,}, {relation}."
            )

        paired = self.paired("polarization")
        if not paired:
            return lead

        gap      = max(abs(flock.mean - control.mean) for flock, control in paired)
        controls = [control for _, control in paired]
        sizes    = oxford([f"{point.size:,}" for point in controls])
        if len(paired) == 1:
            clause     = f"reads {controls[0].mean:.2f} at {sizes} drones"
            difference = f"{gap:.2f}"
        else:
            verb = shift_verb(controls[0].mean, controls[-1].mean)
            if steady(controls):
                clause = f"holds at {controls[0].mean:.2f}"
            elif verb == "holds":
                values = [point.mean for point in controls]
                clause = f"ranges from {rounded_span(min(values), max(values))}"
            else:
                clause = f"{verb} to {controls[-1].mean:.2f}"
            if len(controls) < len(self.sizes):
                clause += f" across the paired sizes of {sizes} drones"
            difference = f"at most {gap:.2f}"
        return (
            f"{lead} The control {clause}, so commanding every drone the "
            f"cruise speed changes how well the flock aligns by {difference}."
        )

    @property
    def anisotropy_section(self) -> str:
        """
        Lays out the flock and the uniform null at each size and neighbor
        rank, distinguishing an unreadable rank from a nearest-rank mean at
        or below a third.
        """
        measured = self.anisotropy.get("flocking", {})
        if not measured:
            return (
                "This sweep did not record neighbor directions by rank. "
                "It cannot show whether the flock has the anisotropy measured "
                "in starlings."
            )

        columns  = [f"{int(size):,}" for size in measured]
        sections = []
        for kind, title in (("neighbor", "Flock"), ("uniform", "Uniform null")):
            readings, crossings = [], []
            for table in measured.values():
                sample = getattr(table, kind)
                readings.append(
                    [
                        rank_reading(count, error, mean)
                        for mean, error, count in zip(
                            sample.mean,
                            sample.error,
                            sample.seeds,
                            strict = True
                        )
                    ]
                )
                crossings.append(
                    "none" if sample.rank is None else f"{sample.rank:.2f}"
                )

            rows = [
                [str(index), *row]
                for index, row in enumerate(zip(*readings, strict=True), start=1)
            ]
            rows.append(["First crossing", *crossings])
            sections.append(markdown_table([title + " rank", *columns], rows))

        sizes = [
            column
            for column, table in zip(columns, measured.values(), strict=True)
            if table.neighbor.above is False
        ]
        if sizes:
            sections.append(
                f"At {oxford(sizes)} drones, the flock shows no excess above "
                "one third at the nearest rank."
            )

        return "\n\n".join(sections)

    @property
    def connectivity(self) -> str:
        """
        Summarizes radio connectivity across flock sizes beside the control
        at the largest sizes.
        """
        flocking = self.measured("connected")
        if not flocking:
            return "This sweep recorded no radio connectivity measurements."

        if len(flocking) == 1:
            lead = (
                f"The largest radio group holds {flocking[0].mean:.2f} of the "
                f"flock at {flocking[0].size:,} drones."
            )
        else:
            lowest  = min(flocking, key=lambda point: point.mean)
            highest = max(flocking, key=lambda point: point.mean)
            span    = rounded_span(lowest.mean, highest.mean)
            if " to " not in span:
                lead = (
                    f"The largest radio group holds {span} of the flock at "
                    f"{self.covered(flocking)}."
                )
            else:
                lead = (
                    f"The largest radio group holds {span} of the flock across "
                    f"sizes, least at {lowest.size:,} drones and most at "
                    f"{highest.size:,}."
                )

        fixed = self.measured("connected", CONTROL)
        if not fixed:
            return lead

        tail        = fixed[-2:] if len(fixed) >= 2 else fixed
        flock_by    = {point.size: point.mean for point in flocking}
        values_text = oxford([f"{point.mean:.2f}" for point in tail])
        sizes_text  = oxford([f"{point.size:,}" for point in tail])
        if all(
            point.size in flock_by and point.mean > flock_by[point.size]
            for point in tail
        ):
            control = (
                f"The control's holds {values_text} at {sizes_text} drones, so "
                "the speed slot spreads a large flock into several radio groups "
                "rather than keeping it in one."
            )
        else:
            control = f"The control's holds {values_text} at {sizes_text} drones."
        return f"{lead} {control}"

    @property
    def correlation(self) -> str:
        """
        Summarizes the speed correlation length over extent across flock
        sizes, its log-log slope, and its gap over the control at the
        largest size both flights measured.
        """
        flocking = self.measured("speed_correlation_ratio")
        norm     = self.norms.get("speed_correlation_ratio")
        if not flocking or norm is None:
            return "This sweep recorded no speed correlation measurements."

        large      = self.large_flocks
        large_span = rounded_span(
            lower = min(point.mean for point in large),
            upper = max(point.mean for point in large)
        )
        if len(large) < len(flocking):
            small_items = [
                f"{point.mean:.2f} at {point.size:,} drones"
                if index == 0
                else f"{point.mean:.2f} at {point.size:,}"
                for index, point in enumerate(
                    point for point in flocking if point not in large
                )
            ]
            lead = (
                "The length over which speeds correlate reads "
                + oxford(
                    items = [
                        *small_items,
                        f"{large_span} of the extent from {large[0].size:,} drones up"
                    ]
                )
            )
        else:
            lead = (
                f"The length over which speeds correlate reads {large_span} of "
                f"the extent {self.reach_of(large)}"
            )

        means = [point.mean for point in flocking]
        scope = "" if len(flocking) == 1 else f" at {self.covered(flocking)}"
        if all(value < norm.figure for value in means):
            norm_part = f"below the starlings' $`{norm.figure:g}`$" + scope
        elif all(value > norm.figure for value in means):
            norm_part = f"above the starlings' $`{norm.figure:g}`$" + scope
        else:
            norm_part = f"against the starlings' $`{norm.figure:g}`$"

        slope      = self.slopes.get("speed_correlation_ratio")
        slope_part = (
            f", with a slope against size on logarithmic axes of "
            f"{slope.reading}"
            if slope is not None
            else ""
        )
        first_sentence = f"{lead}, {norm_part}{slope_part}."

        gap = self.share_gap
        if gap is None:
            return first_sentence

        paired   = self.paired("speed_correlation_ratio")
        controls = [control for _, control in paired]
        named    = (
            "The control, whose speed slot commands every drone the cruise speed,"
        )
        if len(controls) >= 2:
            earlier = controls[:-1]
            if len(earlier) == 1:
                earlier_text = f"{earlier[0].mean:.2f} at {earlier[0].size:,} drones"
            else:
                earlier_span = rounded_span(
                    lower = min(point.mean for point in earlier),
                    upper = max(point.mean for point in earlier)
                )
                if len(paired) == len(self.sizes):
                    earlier_text = f"{earlier_span} up to {earlier[-1].size:,} drones"
                else:
                    sizes        = oxford([f"{point.size:,}" for point in earlier])
                    earlier_text = f"{earlier_span} at {sizes} drones"
            ctrl_lead = (
                f"{named} reads {earlier_text} and {controls[-1].mean:.2f} at "
                f"{controls[-1].size:,}"
            )
        else:
            ctrl_lead = (
                f"{named} reads {controls[0].mean:.2f} at {controls[0].size:,} drones"
            )

        diff, where = gap
        if round(abs(diff), 2) == 0:
            gap_part = f", matching the flock's share at {where}."
        elif diff > 0:
            gap_part = (
                f", leaving the flock's share {diff:.2f} above the control at "
                f"{where}."
            )
        else:
            gap_part = (
                f", leaving the flock's share {abs(diff):.2f} below the control "
                f"at {where}."
            )
        return f"{first_sentence} {ctrl_lead}{gap_part}"

    @property
    def criticality(self) -> str:
        """
        Weighs the sweep against the two signs the starling studies read as
        a flock near a critical point, a speed correlation length growing
        with the flock and a group speed independent of its size, beside the
        polarization where it stays below the starlings'.

        The first sign reads as shown only where the measured length in
        meters rises from each size to the next, so a share reaching the
        starlings' at one size while the length shrinks does not count.
        """
        large = self.large_flocks
        norm  = self.norms.get("speed_correlation_ratio")
        trend = self.speed_by_size
        if (
            not large
            or norm                is None
            or trend               is None
            or trend.rho           is None
            or "speed_by_size" not in self.norms
        ):
            return (
                "This sweep recorded too little to weigh the flock against a "
                "critical point."
            )

        highest = max(point.mean for point in large)
        span    = rounded_span(
            lower = min(point.mean for point in large),
            upper = highest
        )
        if highest < norm.figure / 2:
            against = f"under half the starlings' $`{norm.figure:g}`$"
        elif highest < norm.figure:
            against = f"below the starlings' $`{norm.figure:g}`$"
        else:
            against = f"against the starlings' $`{norm.figure:g}`$"

        gap = self.share_gap
        if gap is None:
            control = ""
        elif round(abs(gap[0]), 2) == 0:
            control = f", and the control's own share matches the flock's at {gap[1]}"
        else:
            side    = "below" if gap[0] > 0 else "above"
            control = (
                f", and the control's own share reads {abs(gap[0]):.2f} {side} "
                f"the flock's at {gap[1]}"
            )

        if self.speed_trends:
            verb  = "falls" if trend.rho < 0 else "rises"
            speed = (
                f"The group speed {verb} with size, at a rank correlation of "
                f"$`{trend.rho:.2f}`$, where a starling flock's holds."
            )
        else:
            speed = (
                "The group speed shows a rank correlation with size of "
                f"$`{trend.rho:.2f}`$, which the sweep cannot tell from the "
                "starlings'."
            )

        confinement = (
            "a rank correlation reads the order of the speeds across sizes "
            "rather than their range, so it cannot show the speed held in a "
            "narrow band"
        )
        lengths = self.lengths(large)
        if highest < norm.figure or self.speed_trends:
            verdict = "So the sweep does not show the flock near a critical point"
        elif len(large) < 2:
            verdict = (
                "So the sweep contradicts neither sign but measured too little "
                "to show either, since a length read at one size cannot show it "
                f"growing with the flock, and {confinement}"
            )
        elif len(lengths) < len(large):
            verdict = (
                "So the sweep contradicts neither sign but measured too little "
                "to show either, since without the length in meters at all those "
                "sizes it cannot show the length growing with the flock, and "
                f"{confinement}"
            )
        elif any(later <= earlier for earlier, later in pairwise(lengths.values())):
            listed = oxford(
                items = [
                    f"{length:.0f} m at {size:,} drones"
                    if index == 0
                    else f"{length:.0f} m at {size:,}"
                    for index, (size, length) in enumerate(lengths.items())
                ]
            )
            verdict = (
                "So the sweep does not show the flock near a critical point, "
                f"since the length itself, {listed}, does not grow with the "
                "flock at every step"
            )
        else:
            verdict = (
                "So the sweep reads the first sign as the starling studies do "
                f"but cannot show the second, since {confinement}, and neither "
                "is a response to a push, the direct test of a critical point"
            )

        ordered = (
            ", and the polarization below the starlings' at "
            f"{self.covered(self.measured('polarization'))} points to a flock "
            "less ordered than a starling flock"
            if self.beneath("polarization")
            else ""
        )
        return (
            f"The length over which speeds correlate holds {span} of the extent "
            f"{self.reach_of(large)}, {against}{control}. {speed} {verdict}{ordered}."
        )

    @property
    def defaulted(self) -> list[str]:
        """
        Names each setting the run summary reads from the package's
        defaults, every one for a sweep that recorded none and each one it
        left out otherwise.
        """
        return [
            label
            for name, label in (
                ("settled_s", "the settling"),
                ("longest_s", "the cap"),
                ("spans", "the relaxation times a run spans"),
                ("neighbors", "the neighbors read"),
                ("range_m", "the radio's range"),
                ("spacing_m", "the launch spacing")
            )
            if name not in self.recorded
        ]

    @property
    def flown(self) -> SweepSettings:
        """
        Reads the settings the sweep recorded, filling each one it left out
        with the package's default, the scale of the α-shape following the
        launch spacing the sweep recorded.
        """
        recorded = self.recorded
        return SweepSettings.from_defaults(
            spacing_m = recorded.get("spacing_m")
        ).model_copy(update=recorded)

    @property
    def group_speed(self) -> str:
        """
        Summarizes the flock's mean group speed across sizes beside its
        Spearman rank correlation with flock size.
        """
        flocking = self.measured("group_speed_m_s")
        norm     = self.norms.get("speed_by_size")
        if not flocking or norm is None:
            return "This sweep recorded no group speed measurements."

        lead = f"The flock's mean speed {shift_phrase(flocking, 'm/s')}"

        if self.speed_by_size is None or self.speed_by_size.rho is None:
            return f"{lead}."

        if all(point.seeds is not None for point in flocking):
            flights = sum(point.seeds for point in flocking)
            unit    = "flight" if flights == 1 else "flights"
            scope   = f"across the {flights:,} {unit}"
        else:
            scope = "across the flights that measured a speed"

        if self.speed_by_size.p is None:
            tail = "The sweep supplies no p-value for this correlation."
        elif self.speed_by_size.p >= 0.05:
            tail = (
                f"At a p-value of {self.speed_by_size.p:.2f}, the sweep does not "
                "show whether the flock's speed depends on its size."
            )
        elif self.speed_trends:
            order = "falls" if self.speed_by_size.rho < 0 else "rises"
            tail  = (
                f"Its speed {order} in rank with its size where a starling "
                "flock's does not, though a rank correlation reads the order of "
                "the speeds rather than their range, so it does not show how far "
                "the speed strays, and the sweep does not measure why."
            )
        else:
            tail = (
                "The sweep cannot tell that correlation from the starlings', and "
                "a rank correlation reads the order of the speeds across sizes "
                "rather than their range, so it does not show the speed "
                "confined."
            )
        return (
            f"{lead}, a Spearman rank correlation with size of "
            f"$`{self.speed_by_size.rho:.2f}`$ {scope}, where starlings show "
            f"none, at $`{norm.figure:g}`$[^cavagna2022]. {tail}"
        )

    @property
    def large_flocks(self) -> list[SweepPoint]:
        """
        Lists the measured speed correlation points at 100 drones and up
        where the sweep measured two or more beside a smaller size, and
        every measured point otherwise.
        """
        flocking = self.measured("speed_correlation_ratio")
        large    = [point for point in flocking if point.size >= 100]
        return large if 2 <= len(large) < len(flocking) else flocking

    @property
    def launched(self) -> dict[int, int]:
        """
        Maps each size the sweep flew to the seeds its run launched, leaving
        out a size whose run recorded none.
        """
        return {
            size: run.seeds
            for size in self.sizes
            if (run := self.runs.get(str(size))) is not None and run.seeds is not None
        }

    @property
    def pilot_summary(self) -> str:
        """
        Gives the pilot duration, launches, and the number of finite times
        behind each mean, leaving out figures absent from older sweeps.
        """
        settings = self.settings
        if settings is None or settings.pilot_s is None or settings.pilot_seeds is None:
            return ""

        total    = settings.pilot_seeds
        unit     = "seed" if total == 1 else "seeds"
        opening  = f" Each pilot lasted {settings.pilot_s:g} s over {total} {unit}."
        readings = [
            (
                size,
                self.runs[str(size)].autocorrelation_seeds,
                self.runs[str(size)].rearrangement_seeds
            )
            for size in self.sizes
        ]
        if all(a is None and b is None for _, a, b in readings):
            return opening
        if all(a == b == total for _, a, b in readings):
            return opening + " Every pilot seed contributed to both relaxation times."
        counts = oxford(
            items = [
                f"{a if a is not None else 'unknown'} and "
                f"{b if b is not None else 'unknown'} at {size:,} drones"
                for size, a, b in readings
            ]
        )
        return (
            f"{opening} The pilot seed counts for heading autocorrelation and "
            f"neighbor rearrangement, respectively, were {counts}."
        )

    @property
    def reach(self) -> str:
        """
        Names the largest size the sweep flew and the most seeds a size
        launched, past which it measured nothing.
        """
        if not self.sizes:
            return "This sweep holds no measurements."

        largest  = f"{max(self.sizes):,}"
        launched = self.launched
        if len(launched) < len(self.sizes):
            return (
                f"The sweep's sizes stop at {largest} drones, so a trend past "
                f"{largest} is outside what it measured, and so is a spread "
                "across launches wider than its seeds show, whose count this "
                "sweep did not record."
            )

        most = max(launched.values())
        show = "seed shows" if most == 1 else "seeds show"
        return (
            f"The sweep's sizes stop at {largest} drones and its seeds at {most} "
            f"a size, so a trend past {largest} or a spread across launches "
            f"wider than {most} {show} is outside what it measured."
        )

    @property
    def recorded(self) -> dict[str, float]:
        """
        Maps each setting the sweep recorded to its value, leaving out each
        one it did not.
        """
        return (
            {}
            if self.settings is None
            else self.settings.model_dump(exclude_none=True)
        )

    @property
    def regions(self) -> dict[str, str]:
        """
        Renders every region The Flock in Still Air reads from the measured
        sweep, keyed by region marker name, each set against the norms saved
        beside the sweep.
        """
        return self.against(self.norms)

    @property
    def run_summary(self) -> str:
        """
        Summarizes the sweep's sizes, run lengths, relaxation times spanned
        by the pilot and the run itself, the neighbors, radio range, and
        border its statistics read, and the seed counts behind each measured
        statistic, under the settings the sweep recorded, naming the
        package's defaults as such where it recorded none.
        """
        if not self.sizes or not all(str(size) in self.runs for size in self.sizes):
            return "This sweep holds no run summary."

        flown      = self.flown
        launched   = self.launched
        sizes_text = oxford([f"{size:,}" for size in self.sizes])
        runs       = [self.runs[str(size)] for size in self.sizes]
        if len(launched) < len(self.sizes):
            seed_intro = ", beside the same launches"
        elif len(set(launched.values())) == 1:
            count      = launched[self.sizes[0]]
            unit       = "seed" if count == 1 else "seeds"
            seed_intro = f", {count} {unit} each, beside the same {unit}"
        else:
            listed = oxford(
                items = [
                    f"{count} {'seed' if count == 1 else 'seeds'} at {size:,} drones"
                    if index == 0
                    else f"{count} at {size:,}"
                    for index, (size, count) in enumerate(launched.items())
                ]
            )
            seed_intro = f", with {listed}, beside the same seeds"

        opening = (
            "The figures and the table below come from one run of "
            f"`thermur fly sweep` at sizes of {sizes_text} drones{seed_intro} "
            "flown again with the speed slot commanding each drone the cruise "
            "speed."
        )

        durations      = [entry.duration_s for entry in runs]
        measured_spans = [duration - flown.settled_s for duration in durations]
        pilot_spans    = [
            measured / slower
            if (slower := entry.pilot_slower_s) is not None and slower > 0
            else None
            for entry, measured in zip(runs, measured_spans, strict=True)
        ]
        run_spans = [
            measured / rearr
            if (rearr := self.mean(size, "rearrangement_s")) is not None and rearr > 0
            else None
            for size, measured in zip(self.sizes, measured_spans, strict=True)
        ]

        if len(set(durations)) == 1:
            duration_part = (
                f"Each size flew a run of {durations[0]:g} s, the first "
                f"{flown.settled_s:g} s of it settling"
            )
        else:
            by_size = oxford(
                items = [
                    f"{duration:g} s at {size:,} drones"
                    for size, duration in zip(self.sizes, durations, strict=True)
                ]
            )
            duration_part = (
                f"The runs lasted {by_size}, the first {flown.settled_s:g} s "
                "settling"
            )

        capped = [
            size
            for size, measured, span in zip(
                self.sizes,
                measured_spans,
                pilot_spans,
                strict = True
            )
            if abs(measured - flown.longest_s) < 1e-6
            and span is not None
            and span      < flown.spans
        ]
        if len(capped) == len(self.sizes):
            cap_part = (
                f", which the {flown.longest_s:g} s cap holds below "
                f"{flown.spans:g} of the slower relaxation time the pilot read "
                "at every size"
            )
        elif capped:
            cap_part = (
                f", with the {flown.longest_s:g} s cap holding "
                f"{oxford([f'{size:,}' for size in capped])} drones below "
                f"{flown.spans:g} of the slower relaxation time the pilot read"
            )
        else:
            cap_part = ""

        unit           = "of it" if cap_part else "of the slower relaxation time"
        first_measured = next(
            (index for index, span in enumerate(pilot_spans) if span is not None),
            None
        )
        pilot_items = [
            (
                "unread"
                if span is None
                else f"{span:.1f} {unit}"
                if index == first_measured
                else f"{span:.1f}"
            )
            + (f" at {size:,} drones" if index == 0 else f" at {size:,}")
            for index, (size, span) in enumerate(
                zip(self.sizes, pilot_spans, strict=True)
            )
        ]
        run_items  = ["unread" if span is None else f"{span:.1f}" for span in run_spans]
        spans_text = (
            f"By the pilot's reading, the settled run spans {oxford(pilot_items)}, "
            "while by the rearrangement time the run itself reads, it spans "
            f"{oxford(run_items)}."
        )
        nearest = "neighbor" if flown.neighbors == 1 else "neighbors"
        reads   = (
            f"Each run was set to span {flown.spans:g} of the slower relaxation "
            "time past the settling. The rearrangement time and the anisotropy "
            "read each drone's "
            f"{flown.neighbors} nearest {nearest}, the radio joins two drones "
            f"within {flown.range_m:g} m of each other in one group, and the "
            "border keeps each tetrahedron narrower than "
            f"{flown.alpha_m / flown.spacing_m:g} launch spacings of "
            f"{flown.spacing_m:g} m, {flown.alpha_m:g} m."
        )
        defaulted = self.defaulted
        if not defaulted:
            assumed = ""
        elif len(defaulted) == 1:
            assumed = (
                " This sweep did not record every setting it flew under, so "
                f"{defaulted[0]} here is the package's default."
            )
        else:
            unrecorded = "the settings" if self.settings is None else "every setting"
            assumed    = (
                f" This sweep did not record {unrecorded} it flew under, so "
                f"{oxford(defaulted)} here are the package's defaults."
            )
        return (
            f"{opening}{self.pilot_summary} {duration_part}{cap_part}. "
            f"{spans_text} {reads} {self.seed_summary}{assumed}"
        )

    @property
    def scaling(self) -> str:
        """
        Lays out each normed statistic over its norm by flock size as a
        Markdown table, leaving a lower-bound norm as measured.
        """
        if not self.sizes:
            return "This sweep holds no measurements."

        ordered = [
            name
            for name in SCALED_STATISTICS
            if name in self.statistics and name in self.norms
        ] + sorted(
            name
            for name in self.statistics
            if name in self.norms and name not in SCALED_STATISTICS
        )
        rows = []
        for name in ordered:
            norm   = self.norms[name]
            points = {point.size: point for point in self.series(name)}
            cells  = []
            for size in self.sizes:
                point = points.get(size)
                if point is None or point.mean is None:
                    cells.append("unread")
                elif norm.above:
                    cells.append(f"{point.mean:.2f}")
                else:
                    cells.append(f"{point.mean / norm.figure:.2f}")
            rows.append([f"`{name}`", *cells])

        return markdown_table(
            header = ["Statistic", *(f"{size:,}" for size in self.sizes)],
            rows   = rows
        )

    @property
    def seed_summary(self) -> str:
        """
        Summarizes the contributing seeds behind each measured mean across
        every statistic and anisotropy rank, naming any statistic, rank, and
        size with fewer seeds than its run launched or with no mean at all,
        and distinguishing older sweeps that recorded only flocking counts.
        """
        points = [
            (flight, point)
            for flights in self.statistics.values()
            for flight, series in flights.items()
            for point in series
        ]
        counted = {flight for flight, point in points if point.seeds is not None}
        if not counted:
            return "This sweep did not record the seeds behind each mean."

        launched = self.launched
        missing  = {flight for flight, point in points if point.seeds is None}
        if (
            len(launched) < len(self.sizes)
            or any(point.size not in launched for _, point in points)
            or missing - {CONTROL}
            or missing & counted
        ):
            return (
                "This sweep recorded the seeds behind only some of its means and "
                "runs, so no statistic is stated to average every seed."
            )

        flock_short = self.shortfalls("flocking")
        counts      = set(launched.values())
        whole       = (
            "the single seed"
            if counts == {1}
            else f"all {min(counts)} seeds"
            if len(counts) == 1
            else "every seed its size launched"
        )
        if missing:
            exceptions = f" except {oxford(flock_short)}" if flock_short else ""
            return (
                f"The flocking means include {whole} at every size{exceptions}. "
                "The sweep did not record how many seeds contributed to each "
                "fixed-speed control mean."
            )

        fixed_short = self.shortfalls(CONTROL)
        if not flock_short and not fixed_short:
            return (
                f"`mise measure` averages {whole} for every statistic at every "
                "size."
            )
        if flock_short and not fixed_short:
            return (
                f"`mise measure` writes each mean and its standard error across "
                f"{whole} at every size except {oxford(flock_short)}."
            )
        if fixed_short and not flock_short:
            return (
                f"`mise measure` writes each mean and its standard error across "
                f"{whole} for every flocking statistic, and in the control "
                f"except {oxford(fixed_short)}."
            )
        return (
            f"`mise measure` writes each mean and its standard error across "
            f"{whole} except {oxford(flock_short)}, and in the control except "
            f"{oxford(fixed_short)}."
        )

    @property
    def shape(self) -> str:
        """
        Summarizes the flock's longest and middle aspect ratios against the
        starling norms.
        """
        longest   = self.measured("aspect_ratio")
        middle    = self.measured("middle_aspect_ratio")
        norm_long = self.norms.get("aspect_ratio")
        norm_mid  = self.norms.get("middle_aspect_ratio")
        if not longest or not middle or norm_long is None or norm_mid is None:
            return "This sweep recorded no shape measurements."

        lo, hi     = min(p.mean for p in longest), max(p.mean for p in longest)
        m_lo, m_hi = min(p.mean for p in middle), max(p.mean for p in middle)
        lo_s, hi_s = ratio_text(lo), ratio_text(hi)
        long_span  = lo_s if lo_s == hi_s else f"{lo_s} to {hi_s}"
        mid_span   = rounded_span(m_lo, m_hi, digits=1)
        mid_norm   = rounded_span(
            digits = 1,
            lower  = m_lo / norm_mid.figure,
            upper  = m_hi / norm_mid.figure
        )
        if lo > norm_long.figure:
            lead = (
                f"The flock is longer than a starling flock, its longest axis "
                f"{long_span} times its thinnest"
            )
        elif hi < norm_long.figure:
            lead = (
                f"The flock is shorter than a starling flock, its longest axis "
                f"{long_span} times its thinnest"
            )
        else:
            lead = (
                f"Across sizes, the flock's longest axis measures {long_span} "
                "times its thinnest"
            )

        return (
            f"{lead} against the starlings' {norm_long.figure:g}, while its "
            f"middle axis over its thinnest, {mid_span}, stands at {mid_norm} "
            f"times the starlings' {norm_mid.figure:g}. Both read the gyration "
            "tensor rather than the border the source measures, which weighs a "
            "long tail of drones more heavily."
        )

    @property
    def share_gap(self) -> tuple[float, str] | None:
        """
        Reads the flock's speed correlation share less the control's at the
        largest size both flights measured.

        Returns:
            The gap beside the phrase naming that size, the largest size
            where it is the largest the sweep flew, or `None` where no size
            holds both readings.
        """
        paired = self.paired("speed_correlation_ratio")
        if not paired:
            return None

        flock, control = paired[-1]
        return flock.mean - control.mean, (
            "the largest size"
            if flock.size == max(self.sizes, default=flock.size)
            else f"{flock.size:,} drones, the largest size both flights measured"
        )

    @property
    def spacing(self) -> str:
        """
        Summarizes nearest-neighbor spacing beside the outdoor drone norm
        and border density relative to the α-shape radius and an even
        density.
        """
        spacing = self.measured("spacing_m")
        norm    = self.norms.get("spacing_m")
        if spacing and norm is not None:
            inside = [f"{point.size:,}" for point in spacing if norm.holds(point.mean)]
            limits   = norm.bounds
            band     = f"the outdoor drone flock's {limits[0]:g} to {limits[1]:g} m"
            relation = (
                f"inside {band} at {oxford(inside)} drones."
                if inside
                else f"outside {band} at {self.covered(spacing)}."
            )
            distance  = shift_phrase(spacing, "m", digits=0)
            sentences = [f"The nearest-neighbor distance {distance}, {relation}"]
        else:
            sentences = ["This sweep recorded no spacing measurements."]

        if not spacing:
            for reading in self.measured("border_density"):
                error = "" if reading.error is None else f" ± {reading.error:.2f}"
                sentences.append(
                    f"At {reading.size:,} drones, the border reads "
                    f"{reading.mean:.2f}{error}"
                    f"{self.seed_phrase(reading, reading.size)}."
                )
            return " ".join(sentences)

        alpha_m = self.flown.alpha_m
        border  = {point.size: point for point in self.series("border_density")}

        for point in [entry for entry in spacing if entry.mean > alpha_m]:
            reading   = border.get(point.size)
            seed_part = self.seed_phrase(reading, point.size)
            caveat    = (
                ", a reading of the α rather than of the flock"
                if reading is not None and self.partial(reading)
                else ""
            )
            if reading is None or reading.mean is None:
                clause = "the border is unread"
            elif reading.error is not None:
                within = (
                    ", within two standard errors of an even density"
                    if abs(Decimal(str(reading.mean)) - 1) <= 2 * Decimal(
                        str(reading.error)
                    )
                    else ""
                )
                clause = (
                    f"the border reads $`{reading.mean:.2f} \\pm "
                    f"{reading.error:.2f}`${seed_part}{within}{caveat}"
                )
            else:
                clause = f"the border reads {reading.mean:.2f}{seed_part}{caveat}"
            sentences.append(
                f"At {point.size:,} drones, where neighbors sit "
                f"{point.mean:.0f} m apart against the α-shape's {alpha_m:g} m, "
                f"{clause}."
            )

        dense_border = [
            (point.size, reading)
            for point in spacing
            if point.mean <= alpha_m
            and (reading := border.get(point.size)) is not None
            and reading.mean is not None
        ]
        if dense_border:
            vals  = oxford([f"{reading.mean:.2f}" for _, reading in dense_border])
            sizes = oxford([f"{size:,}" for size, _ in dense_border])
            sentences.append(
                f"At {sizes} drones, where neighbors sit within the α-shape's "
                f"{alpha_m:g} m, the border reads {vals}, "
                f"{border_verdict([reading for _, reading in dense_border])}."
            )

        return " ".join(sentences)

    @property
    def speed_trends(self) -> bool:
        """
        Reads whether the group speed moves with the flock size, meaning
        a rank correlation significant at 0.05 and stronger than the
        starlings', which a sweep recording neither leaves `False`.
        """
        norm  = self.norms.get("speed_by_size")
        trend = self.speed_by_size
        return (
            norm               is not None
            and trend          is not None
            and trend.p        is not None
            and trend.rho      is not None
            and trend.p             < 0.05
            and abs(trend.rho)      > abs(norm.figure)
        )

    @property
    def turning_wave(self) -> str:
        """
        Summarizes the turning wave crossing speed across sizes, its log-log
        slope, its position against the starling range, and its comparison
        to the control at each size both flights measured.
        """
        flocking = self.measured("wave_speed_m_s")
        norm     = self.norms.get("wave_speed_m_s")
        if not flocking or norm is None:
            return "This sweep recorded no turning wave measurements."

        low, high = norm.bounds
        band      = f"{low:g} to {high:g} m/s"
        lead      = f"The crossing speed {shift_phrase(flocking, 'm/s', digits=0)}"

        slope      = self.slopes.get("wave_speed_m_s")
        slope_part = f", a slope of {slope.reading}," if slope is not None else ""
        inside     = [f"{point.size:,}" for point in flocking if norm.holds(point.mean)]
        if inside:
            band_part = (
                f" and sits within the starlings' {band} at "
                f"{oxford(inside)} drones."
            )
        elif (
            min(point.mean for point in flocking)     < low
            and max(point.mean for point in flocking) > high
        ):
            band_part = f" and crosses the starlings' {band} between sizes."
        elif max(point.mean for point in flocking) < low:
            band_part = f" and stays below the starlings' {band}."
        else:
            band_part = f" and stays above the starlings' {band}."

        first_sentence = f"{lead}{slope_part}{band_part}"
        paired         = self.paired("wave_speed_m_s")
        if not paired:
            return first_sentence

        same      = []
        different = []
        for flock, control in paired:
            if (
                flock.error       is not None
                and control.error is not None
                and abs(flock.mean - control.mean) <= hypot(flock.error, control.error)
            ):
                same.append(f"{flock.size:,}")
            else:
                different.append(f"{control.mean:.0f} m/s at {control.size:,}")

        caveat = (
            ", so this estimator here reads how the flock's extent grows "
            "against the times its drones turn rather than a turn handed from "
            "drone to drone through speed, and it says nothing yet on "
            "information transfer."
        )
        if same and different:
            control_sentence = (
                f"The control reads the same speeds within their standard "
                f"errors at {oxford(same)} drones, while reading "
                f"{oxford(different)}{caveat}"
            )
        elif same:
            agreed = (
                "every size"
                if self.complete(flock for flock, _ in paired)
                else f"{oxford(same)} drones, each size both flights measured"
            )
            control_sentence = (
                "The control reads the same speeds within their standard "
                f"errors at {agreed}{caveat}"
            )
        else:
            control_sentence = f"The control reads {oxford(different)}."

        return f"{first_sentence} {control_sentence}"

    def against(self, norms: dict[str, Norm]) -> dict[str, str]:
        """
        Renders every region The Flock in Still Air reads from the measured
        sweep, keyed by region marker name, each set against `norms` in
        place of the copy saved beside the sweep.

        The run's digest covers the sweep as its file saves it and then as
        `norms` set it, so it moves with a chart point the prose does not
        quote and with a saved norm, which the site's widget divides each
        statistic by though no region reads it.
        """
        sweep = self.model_copy(update={"norms": norms})
        data  = dumps(
            [record.model_dump(mode="json") for record in (self, sweep)],
            sort_keys = True
        )
        digest = sha256(data.encode()).hexdigest()
        return {
            "alignment"    : sweep.alignment,
            "anisotropy"   : sweep.anisotropy_section,
            "connectivity" : sweep.connectivity,
            "correlation"  : sweep.correlation,
            "criticality"  : sweep.criticality,
            "group_speed"  : sweep.group_speed,
            "run"          : f"{sweep.run_summary}\n\n<!-- Sweep SHA-256 {digest} -->",
            "scaling"      : sweep.scaling,
            "shape"        : sweep.shape,
            "spacing"      : sweep.spacing,
            "sweep_limits" : sweep.reach,
            "turning_wave" : sweep.turning_wave
        }

    def beneath(self, statistic: str) -> bool:
        """
        Reads whether the flock measured `statistic` under a norm and every
        measured mean falls below the norm's lower bound.
        """
        norm   = self.norms.get(statistic)
        points = self.measured(statistic)
        return (
            norm is not None
            and bool(points)
            and all(point.mean < norm.bounds[0] for point in points)
        )

    def complete(self, points: Iterable[SweepPoint]) -> bool:
        """
        Reads whether `points` hold a reading at each size the sweep flew.
        """
        return {point.size for point in points}.issuperset(self.sizes)

    @model_validator(mode="after")
    def counted(self) -> Self:
        """
        Holds each mean's contributing seeds, a statistic's and an
        anisotropy rank's alike, to the seeds the run at its size launched.

        Raises:
            ValueError: Naming each statistic or anisotropy sample, flight,
                        and size whose mean counts more seeds than its run
                        launched.
        """
        launched = self.launched
        counts   = [
            (f"`{name}`", flight, point.size, point.seeds)
            for name, flights in self.statistics.items()
            for flight, points in flights.items()
            for point in points
            if point.seeds is not None
        ] + [
            (f"The {title} anisotropy", flight, int(size), max(sample.seeds))
            for flight, sized in self.anisotropy.items()
            for size, pair in sized.items()
            for title, sample in pair.titled
            if sample.seeds and size.isdecimal()
        ]
        over = [
            f"{name} counts {count} seeds under `{flight}` at {size:,} drones, "
            f"where the run launched {launched[size]}"
            for name, flight, size, count in counts
            if size in launched and count > launched[size]
        ]
        if self.settings and (total := self.settings.pilot_seeds) is not None:
            over += [
                f"The pilot's {name} at {size} drones counts {count} seeds "
                f"but launched {total}"
                for size, run in self.runs.items()
                for name, count in (
                    ("autocorrelation", run.autocorrelation_seeds),
                    ("rearrangement", run.rearrangement_seeds)
                )
                if count is not None and count > total
            ]
        if over:
            raise ValueError(oxford(over))

        return self

    def covered(self, points: Iterable[SweepPoint]) -> str:
        """
        Phrases the sizes a claim over `points` holds at, as `every size`
        where they hold each size the sweep flew and as `every measured
        size` where one is missing.
        """
        return "every size" if self.complete(points) else "every measured size"

    def lengths(self, points: Iterable[SweepPoint]) -> dict[int, float]:
        """
        Reads the mean of the lengths measured in meters at each frame.
        Separately averaged shares and extents cannot recover that mean.
        """
        return {
            point.size: length
            for point in points
            if (length := self.mean(point.size, "speed_correlation_m")) is not None
        }

    def mean(self, size: int, statistic: str, flight: str = "flocking") -> float | None:
        """
        Reads the mean of `statistic` for `flight` at `size`, or `None`
        where unmeasured.
        """
        for point in self.series(statistic, flight):
            if point.size == size:
                return point.mean

        return None

    def measured(
        self,
        statistic : str,
        flight    : str = "flocking"
    ) -> list[SweepPoint]:
        """
        Lists each point of `statistic` for `flight` that carries a mean.
        """
        return [
            point
            for point in self.series(statistic, flight)
            if point.mean is not None
        ]

    def paired(self, statistic: str) -> list[tuple[SweepPoint, SweepPoint]]:
        """
        Pairs the flocking and control points of `statistic` at each size
        where both carry a mean.
        """
        fixed = {point.size: point for point in self.measured(statistic, CONTROL)}
        return [
            (point, fixed[point.size])
            for point in self.measured(statistic)
            if point.size in fixed
        ]

    def partial(self, point: SweepPoint) -> bool:
        """
        Reports whether fewer seeds measured `point` than the run at its
        size launched, which is false where either count was not recorded.
        """
        total = self.launched.get(point.size)
        return total is not None and point.seeds is not None and point.seeds < total

    def reach_of(self, large: Sequence[SweepPoint]) -> str:
        """
        Phrases the sizes a reading over `large`, the points `large_flocks`
        lists, holds at, naming the one size of a single point, the smallest
        size where smaller ones are left out, and the measured sizes alone
        where a size the sweep flew is missing.
        """
        if len(large) == 1:
            return f"at {large[0].size:,} drones"
        if len(large) < len(self.measured("speed_correlation_ratio")):
            return f"from {large[0].size:,} drones up"

        return "across sizes" if self.complete(large) else "across the measured sizes"

    @model_validator(mode="after")
    def renderable(self) -> Self:
        """
        Holds the anisotropy to the sizes the sweep flew and to one count of
        neighbor ranks across every sample, and the norm of each statistic
        the sweep measured to a figure other than zero, a lower bound's
        included, so every region and the site's widget, each dividing by
        that figure, render from what validates.

        Raises:
            ValueError: Naming each anisotropy size the sweep did not fly,
                        the rank counts where the samples differ, and each
                        norm whose figure is zero.
        """
        sized = [
            (flight, size, pair)
            for flight, tables in self.anisotropy.items()
            for size, pair in tables.items()
        ]
        stray = [
            f"The anisotropy under `{flight}` names a size of `{size}` the sweep "
            "did not fly"
            for flight, size, _ in sized
            if not size.isdecimal() or int(size) not in self.sizes
        ]
        ranks = {len(sample.mean) for _, _, pair in sized for _, sample in pair.titled}
        if len(ranks) > 1:
            stray.append(
                f"The anisotropy samples read {oxford(sorted(map(str, ranks)))} "
                "ranks, where every sample reads the same ranks"
            )
        stray += [
            f"The norm of `{name}` sets a figure of zero, which the page divides "
            "its statistic by"
            for name, norm in self.norms.items()
            if name in self.statistics and norm.figure == 0
        ]
        if stray:
            raise ValueError(oxford(stray))

        return self

    def seed_phrase(self, point: SweepPoint | None, size: int) -> str:
        """
        Phrases the contributing seed count of `point` at `size`, or returns
        an empty string when seed counts were not recorded.
        """
        if point is None or point.seeds is None:
            return ""

        total = self.launched.get(size)
        if total is not None and point.seeds < total:
            unit = "seed" if total == 1 else "seeds"
            return f" across {point.seeds} of the {total} {unit}"
        if total == 1:
            return " across the single seed"
        if total is not None:
            return f" across all {total} seeds"

        return f" across {point.seeds} {'seed' if point.seeds == 1 else 'seeds'}"

    def series(
        self,
        statistic : str,
        flight    : str = "flocking"
    ) -> tuple[SweepPoint, ...]:
        """
        Reads the summary points recorded for `statistic` under `flight`.
        """
        return self.statistics.get(statistic, {}).get(flight, ())

    def shortfalls(self, flight: str) -> list[str]:
        """
        Lists each statistic and size in `flight` whose contributing seed
        count falls below the seeds its run launched, whose mean is unread,
        or whose series holds no point at that size, in the order of the
        statistics' labels, then each size whose anisotropy counts fewer
        seeds or reads no mean at some rank, or where a sweep recording
        anisotropy holds none for `flight`, for a sweep recording both
        counts throughout.
        """
        launched = self.launched
        scalars  = []
        for name in sorted(
            self.statistics,
            key = lambda key: STATISTIC_LABELS.get(key, key)
        ):
            label  = STATISTIC_LABELS.get(name, name.replace("_", " "))
            points = {point.size: point for point in self.series(name, flight)}
            for size in self.sizes:
                point = points.get(size)
                short = (
                    "unrecorded" if point is None else point.shortfall(launched[size])
                )
                if short:
                    scalars.append(f"{label} at {size:,} drones ({short})")

        ranked = []
        tables = self.anisotropy.get(flight, {})
        for size in self.sizes:
            pair = tables.get(str(size))
            if pair is None:
                if self.anisotropy:
                    ranked.append(f"the anisotropy at {size:,} drones (unrecorded)")
                continue

            ranked += [
                f"the {title} anisotropy at {size:,} drones ({short})"
                for title, sample in pair.titled
                if (short := sample.shortfall(launched[size]))
            ]
        return scalars + ranked


def border_verdict(readings: Sequence[SweepPoint]) -> str:
    """
    Phrases which side of an even density of 1 the border densities in
    `readings` fall on, comparing the border with the core only where every
    mean clears 1 by at least two of its standard errors.
    """
    low  = min(reading.mean for reading in readings)
    high = max(reading.mean for reading in readings)
    if low == high == 1:
        return "equal to an even density of 1"
    if low < 1 < high:
        return "straddling an even density of 1"
    if low == 1 or high == 1:
        return ("at or below" if high == 1 else "at or above") + " an even density of 1"

    below = high < 1

    side        = "below" if below else "above"
    unsupported = (
        f"{side} an even density, though two standard errors do not support "
        f"that{' at every size' if len(readings) > 1 else ''}"
    )
    if any(reading.error is None for reading in readings):
        return unsupported

    sigmas = [
        abs(Decimal(str(reading.mean)) - 1) / Decimal(str(reading.error))
        for reading in readings
        if reading.error
    ]
    if sigmas and min(sigmas) < 2.0:
        return unsupported

    subject    = "each " if len(readings) > 1 else ""
    conclusion = (
        "so the core is denser than the border rather than the denser border "
        "of a starling flock"
        if below
        else "matching the denser border of a starling flock"
    )
    if not sigmas:
        return (
            f"{subject}{side} an even density with a standard error of zero, "
            f"{conclusion}"
        )

    least      = min(sigmas)
    floor      = int(least)
    comparator = "more than" if least > floor else "at least"
    return (
        f"{subject}{side} an even density by {comparator} {floor} standard "
        f"errors, {conclusion}"
    )


def oxford(items: Sequence[str]) -> str:
    """
    Joins `items` as an English list with an Oxford comma before `and`.
    """
    match items:
        case []            : return ""
        case [only]        : return only
        case [first, last] : return f"{first} and {last}"
        case [*head, last] : return f"{', '.join(head)}, and {last}"


def rank_reading(count: int, error: float | None, mean: float | None) -> str:
    """
    Pairs a rank's mean with its standard error and seed count, retaining
    the mean when the sweep supplies no error.
    """
    if mean is None:
        return "unread"
    if error is None:
        return f"{mean:.4f} (SE unavailable, {count})"

    return f"{mean:.4f} ± {error:.4f} ({count})"


def ratio_text(value: float) -> str:
    """
    Formats an aspect ratio as a whole number at ten or above and to one
    decimal place below ten.
    """
    return f"{value:.0f}" if value >= 10 else f"{value:.1f}"


def rounded_span(lower: float, upper: float, digits: int = 2) -> str:
    """
    Formats `lower` through `upper` to `digits` decimal places, collapsing
    to a single figure when both round identically.
    """
    lo_text = f"{lower:.{digits}f}"
    hi_text = f"{upper:.{digits}f}"
    return lo_text if lo_text == hi_text else f"{lo_text} to {hi_text}"


def shift_phrase(points: Sequence[SweepPoint], unit: str, digits: int = 2) -> str:
    """
    Phrases how a measured quantity moves across `points`, distinguishing a
    single size, an unchanged rounded value, and a rise or fall.
    """
    first, last = points[0], points[-1]
    if len(points) == 1:
        return f"reads {first.mean:.{digits}f} {unit} at {first.size:,} drones"

    verb = shift_verb(first.mean, last.mean, digits=digits)
    if verb == "holds" and not steady(points, digits):
        values = [point.mean for point in points]
        span   = rounded_span(min(values), max(values), digits)
        return f"ranges from {span} {unit} across sizes"
    if verb == "holds":
        return (
            f"holds at {first.mean:.{digits}f} {unit} from {first.size:,} to "
            f"{last.size:,} drones"
        )

    return (
        f"{verb} from {first.mean:.{digits}f} {unit} at {first.size:,} drones "
        f"to {last.mean:.{digits}f} {unit} at {last.size:,}"
    )


def shift_verb(first: float, last: float, digits: int = 2) -> str:
    """
    Names whether a quantity falls, rises, or holds from `first` to `last`
    at `digits` decimal places.
    """
    start = round(first, digits)
    end   = round(last, digits)
    if end < start:
        return "falls"
    if end > start:
        return "rises"

    return "holds"


def steady(points: Sequence[SweepPoint], digits: int = 2) -> bool:
    """
    Checks whether every reading has the same displayed value.
    """
    return len({f"{point.mean:.{digits}f}" for point in points}) == 1
