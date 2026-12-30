"""
Holds `StillAir`, the validated record of
`docs/.vitepress/lib/measured/still-air.json` that `mise measure` writes
from a sweep, beside the region renderers `mise render` calls to write the
scaling table, run summary, anisotropy readings, and each result paragraph
of The Flock in Still Air.
"""

from collections.abc import Sequence
from decimal         import Decimal
from math            import hypot
from pathlib         import Path
from pydantic        import BaseModel, NonNegativeInt, PositiveInt, ValidationError, model_validator
from typing          import Self

from thermur.docs.pages          import markdown_table
from thermur.environment.schemas import NonNegative
from thermur.metrics.norms       import Norm
from thermur.metrics.sweep       import CONTROL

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
    "speed_correlation_ratio" : "speed correlation length",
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
    def check_ranks(self) -> Self:
        """
        Requires one mean, standard error, and seed count per rank.
        """
        if not len(self.mean) == len(self.error) == len(self.seeds):
            raise ValueError(
                "Anisotropy means, errors, and seed counts must cover the same ranks"
            )
        return self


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

    rearrangement_s: float | None = None
    """
    The pilot flight's mean neighbor rearrangement time, in seconds.
    """

    seeds: NonNegativeInt | None = None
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
    The settings a sweep flew under that its page states beside the
    statistics.
    """

    alpha_m: float
    """
    The scale of the α-shape each border density is read from, in meters.
    """

    longest_s: float
    """
    The longest run past the settling, in seconds.
    """

    pilot_s: float
    """
    The length of each size's pilot flight, in seconds.
    """

    pilot_seeds: int
    """
    The count of seeds each size's pilot flew.
    """

    settled_s: float
    """
    The settling at the start of each run, in seconds.
    """

    spans: float
    """
    The relaxation times a run spans past the settling where `longest_s`
    allows.
    """


class SweepSlope(SweepRecord):
    """
    One statistic's log-log slope against flock size beside its standard
    error.
    """

    error: NonNegative | None
    """
    The standard error of `slope`.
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


class StillAir(SweepRecord):
    """
    The measured still-air sweep `mise measure` writes into
    `still-air.json`, rendering each generated table and result paragraph on
    The Flock in Still Air directly from its fields.
    """

    anisotropy: dict[str, dict[PositiveInt, dict[str, RankSample]]] = {}
    """
    Neighbor anisotropy readings by flight, flock size, and sample kind
    (`neighbor` or `uniform`).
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
    The settings the sweep flew under, or `None` for a sweep saved without
    them.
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
    The Spearman rank correlation of group speed with flock size.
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
        norm and the fixed-speed control.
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
        means     = [point.mean for point in flocking if point.mean is not None]
        if all(value < low for value in means):
            relation = f"below the starlings' {norm_text} at every size"
        elif all(value > high for value in means):
            relation = f"above the starlings' {norm_text} at every size"
        elif all(low <= value <= high for value in means):
            relation = f"within the starlings' {norm_text} at every size"
        else:
            inside = [
                f"{point.size:,}"
                for point in flocking
                if point.mean is not None and low <= point.mean <= high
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
            f"{lead} The control {clause}, so fixing the commanded speed "
            f"changes how well the flock aligns by {difference}."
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

        columns  = [f"{size:,}" for size in measured]
        sections = []
        for kind, title in (("neighbor", "Flock"), ("uniform", "Uniform null")):
            readings, crossings = [], []
            for table in measured.values():
                sample = table[kind]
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
            if table["neighbor"].above is False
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
        Summarizes radio connectivity across flock sizes beside the
        fixed-speed control at the largest sizes.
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
                    "every size."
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
        sizes, its log-log slope, and its gap over the fixed-speed control.
        """
        flocking = self.measured("speed_correlation_ratio")
        norm     = self.norms.get("speed_correlation_ratio")
        if not flocking or norm is None:
            return "This sweep recorded no speed correlation measurements."

        small = [point for point in flocking if point.size < 100]
        large = [point for point in flocking if point.size >= 100]
        if small and len(large) >= 2:
            small_items = [
                f"{point.mean:.2f} at {point.size:,} drones"
                if index == 0
                else f"{point.mean:.2f} at {point.size:,}"
                for index, point in enumerate(small)
            ]
            large_span = rounded_span(
                lower = min(point.mean for point in large),
                upper = max(point.mean for point in large)
            )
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
            span = rounded_span(
                lower = min(point.mean for point in flocking),
                upper = max(point.mean for point in flocking)
            )
            scope = (
                f"at {flocking[0].size:,} drones"
                if len(flocking) == 1
                else "across sizes"
            )
            lead = (
                f"The length over which speeds correlate reads {span} "
                f"of the extent {scope}"
            )

        means    = [point.mean for point in flocking]
        coverage = " at every size" if len(flocking) > 1 else ""
        if all(value < norm.figure for value in means):
            norm_part = f"below the starlings' $`{norm.figure:g}`${coverage}"
        elif all(value > norm.figure for value in means):
            norm_part = f"above the starlings' $`{norm.figure:g}`${coverage}"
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

        paired = self.paired("speed_correlation_ratio")
        if not paired:
            return first_sentence

        controls = [control for _, control in paired]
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
                f"The control reads {earlier_text} and {controls[-1].mean:.2f} at "
                f"{controls[-1].size:,} drones"
            )
        else:
            ctrl_lead = (
                f"The control reads {controls[0].mean:.2f} at "
                f"{controls[0].size:,} drones"
            )

        diff = paired[-1][0].mean - paired[-1][1].mean
        if round(abs(diff), 2) == 0:
            gap_part = ", matching the flock's share there."
        elif diff > 0:
            gap_part = (
                f", leaving the flock's share {diff:.2f} above the control there."
            )
        else:
            gap_part = (
                f", leaving the flock's share {abs(diff):.2f} below the control there."
            )
        return f"{first_sentence} {ctrl_lead}{gap_part}"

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
            total = sum(point.seeds for point in flocking if point.seeds is not None)
            scope = f"across the {total:,} flights"
        else:
            scope = "across the measured flights"

        if self.speed_by_size.p is None:
            tail = "The sweep supplies no p-value for this correlation."
        elif self.speed_by_size.p >= 0.05:
            tail = (
                f"At a p-value of {self.speed_by_size.p:.2f}, the sweep does not "
                "show whether the flock's speed depends on its size."
            )
        elif abs(self.speed_by_size.rho) > abs(norm.figure):
            tail = (
                "Its speed is not confined the way a starling flock's is, and "
                "the sweep does not measure why."
            )
        else:
            tail = "The correlation is no stronger than the starling reference."
        return (
            f"{lead}, a Spearman rank correlation with size of "
            f"$`{self.speed_by_size.rho:.2f}`$ {scope}, where starlings show "
            f"none, at $`{norm.figure:g}`$[^cavagna2022]. {tail}"
        )

    @property
    def regions(self) -> dict[str, str]:
        """
        Gathers every rendered region The Flock in Still Air reads from the
        measured sweep, keyed by region marker name.
        """
        return {
            "alignment"    : self.alignment,
            "anisotropy"   : self.anisotropy_section,
            "connectivity" : self.connectivity,
            "correlation"  : self.correlation,
            "group_speed"  : self.group_speed,
            "run"          : self.run_summary,
            "scaling"      : self.scaling,
            "shape"        : self.shape,
            "spacing"      : self.spacing,
            "turning_wave" : self.turning_wave
        }

    @property
    def run_summary(self) -> str:
        """
        Summarizes the sweep's sizes, run lengths, relaxation times spanned
        by the pilot and the run itself, and the seed counts behind each
        measured statistic.
        """
        if not self.sizes or not all(str(size) in self.runs for size in self.sizes):
            return "This sweep holds no run summary."

        sweep      = self.settings
        sizes_text = oxford([f"{size:,}" for size in self.sizes])
        runs       = [self.runs[str(size)] for size in self.sizes]
        run_seeds  = [entry.seeds for entry in runs]
        if all(count is not None for count in run_seeds):
            counts = [count for count in run_seeds if count is not None]
            if len(set(counts)) == 1:
                unit       = "seed" if counts[0] == 1 else "seeds"
                seed_intro = f", {counts[0]} {unit} each, beside the same {unit}"
            else:
                listed = oxford(
                    items = [
                        f"{count} {'seed' if count == 1 else 'seeds'} at "
                        f"{size:,} drones"
                        if index == 0
                        else f"{count} at {size:,}"
                        for index, (size, count) in enumerate(
                            zip(self.sizes, counts, strict=True)
                        )
                    ]
                )
                seed_intro = f", with {listed}, beside the same seeds"
        else:
            seed_intro = ", beside the same launches"

        opening = (
            "The figures and the table below come from one run of "
            f"`thermur fly sweep` at sizes of {sizes_text} drones{seed_intro} "
            "in the fixed-speed control."
        )

        durations = [entry.duration_s for entry in runs]
        if len(set(durations)) == 1:
            duration_part = f"Each size flew a run of {durations[0]:g} s"
        else:
            by_size = oxford(
                items = [
                    f"{duration:g} s at {size:,} drones"
                    for size, duration in zip(self.sizes, durations, strict=True)
                ]
            )
            duration_part = f"The runs lasted {by_size}"

        seeds_text = self.seed_summary(run_seeds)
        if sweep is None:
            return (
                f"{opening} {duration_part}. This sweep did not record the settings "
                f"it flew under. {seeds_text}"
            )

        settled_s      = sweep.settled_s
        duration_part += f", the first {settled_s:g} s settling"
        measured_spans = [duration - settled_s for duration in durations]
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

        capped = [
            size
            for size, measured, span in zip(
                self.sizes,
                measured_spans,
                pilot_spans,
                strict = True
            )
            if abs(measured - sweep.longest_s) < 1e-6
            and span is not None
            and span      < sweep.spans
        ]
        if len(capped) == len(self.sizes):
            cap_part = (
                f", which the {sweep.longest_s:g} s cap holds below "
                f"{sweep.spans:g} of the slower relaxation time the pilot read "
                "at every size"
            )
        elif capped:
            cap_part = (
                f", with the {sweep.longest_s:g} s cap holding "
                f"{oxford([f'{size:,}' for size in capped])} drones below "
                f"{sweep.spans:g} of the slower relaxation time the pilot read"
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
            f"{oxford(run_items)}. The pilot behind each reading flew "
            f"{sweep.pilot_seeds} {'seed' if sweep.pilot_seeds == 1 else 'seeds'} "
            f"for {sweep.pilot_s:g} s."
        )

        return f"{opening} {duration_part}{cap_part}. {spans_text} {seeds_text}"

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
                else f"outside {band} at every size."
            )
            distance  = shift_phrase(spacing, "m", digits=0)
            sentences = [f"The nearest-neighbor distance {distance}, {relation}"]
        else:
            sentences = ["This sweep recorded no spacing measurements."]

        if self.settings is None or not spacing:
            if self.settings is None:
                sentences.append("This sweep did not record the scale of the α-shape.")
            for reading in self.measured("border_density"):
                error = "" if reading.error is None else f" ± {reading.error:.2f}"
                sentences.append(
                    f"At {reading.size:,} drones, the border reads "
                    f"{reading.mean:.2f}{error}"
                    f"{self.seed_phrase(reading, reading.size)}."
                )
            return " ".join(sentences)

        alpha_m = self.settings.alpha_m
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
    def turning_wave(self) -> str:
        """
        Summarizes the turning wave crossing speed across sizes, its log-log
        slope, its position against the starling range, and its comparison
        to the fixed-speed control.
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
            coverage = (
                "every size"
                if {point.size for point, _ in paired} == set(self.sizes)
                else f"{oxford(same)} drones"
            )
            control_sentence = (
                "The control reads the same speeds within their standard "
                f"errors at {coverage}{caveat}"
            )
        else:
            control_sentence = f"The control reads {oxford(different)}."

        return f"{first_sentence} {control_sentence}"

    @model_validator(mode="after")
    def check_counts(self) -> Self:
        """
        Checks that the two anisotropy samples cover the same ranks at each
        size and that no count exceeds the number of seeds flown.
        """
        for name, flights in self.statistics.items():
            for flight, points in flights.items():
                for point in points:
                    run = self.runs.get(str(point.size))
                    if (
                        run
                        and run.seeds   is not None
                        and point.seeds is not None
                        and point.seeds      > run.seeds
                    ):
                        raise ValueError(
                            f"{name} in {flight} at {point.size} drones has "
                            f"{point.seeds} contributing seeds, above {run.seeds} flown"
                        )
        for flight, tables in self.anisotropy.items():
            ranks = None
            for size, samples in tables.items():
                if samples.keys() != {"neighbor", "uniform"}:
                    raise ValueError(
                        f"Anisotropy in {flight} at {size} drones requires "
                        "neighbor and uniform samples"
                    )
                run = self.runs.get(str(size))
                for sample in samples.values():
                    if ranks is not None and len(sample.mean) != ranks:
                        raise ValueError(
                            f"Anisotropy in {flight} must cover the same ranks "
                            "at every size"
                        )
                    ranks = len(sample.mean)
                    if (
                        run
                        and run.seeds is not None
                        and max(sample.seeds, default=0) > run.seeds
                    ):
                        raise ValueError(
                            f"Anisotropy in {flight} at {size} drones "
                            f"exceeds {run.seeds} seeds"
                        )
        return self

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
        Pairs the flocking and fixed-speed points of `statistic` at each
        size where both carry a mean.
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
        run = self.runs.get(str(point.size))
        return (
            run             is not None
            and run.seeds   is not None
            and point.seeds is not None
            and point.seeds      < run.seeds
        )

    @classmethod
    def read(cls, path: Path, *, root: Path = Path()) -> Self:
        """
        Validates the JSON file at `path` into a `StillAir` record.
        """
        try:
            return cls.model_validate_json((root / path).read_text(encoding="utf-8"))
        except ValidationError as error:
            raise ValidationError.from_exception_data(
                str(path),
                error.errors()
            ) from None

    def seed_phrase(self, point: SweepPoint | None, size: int) -> str:
        """
        Phrases the contributing seed count of `point` at `size`, or returns
        an empty string when seed counts were not recorded.
        """
        if point is None or point.seeds is None:
            return ""

        total = self.runs[str(size)].seeds if str(size) in self.runs else None
        if self.partial(point):
            return f" across {point.seeds} of the {total} seeds"
        if total == 1:
            return " across the single seed"
        if total is not None:
            return f" across all {total} seeds"

        return f" across {point.seeds} {'seed' if point.seeds == 1 else 'seeds'}"

    def seed_summary(self, run_seeds: Sequence[int | None]) -> str:
        """
        Summarizes the contributing seeds behind each measured mean across
        every statistic, naming any statistic and size with fewer seeds than
        the run launched.
        """
        recorded = any(
            point.seeds is not None
            for flights in self.statistics.values()
            for points in flights.values()
            for point in points
        )
        if not recorded:
            return "This sweep did not record the seeds behind each mean."

        counts = set(run_seeds)
        if counts == {1}:
            full = "the single seed"
        elif len(counts) == 1 and None not in counts:
            full = f"all {run_seeds[0]} seeds"
        else:
            full = "every seed"

        sentences = []
        for flight, subject in (("flocking", "flock"), (CONTROL, "control")):
            known, unknown, exceptions = [], [], []
            for name in sorted(
                self.statistics,
                key = lambda key: STATISTIC_LABELS.get(key, key)
            ):
                for point in self.series(name, flight):
                    label = STATISTIC_LABELS.get(name, name.replace("_", " "))
                    where = f"{label} at {point.size:,} drones"
                    if point.seeds is None:
                        unknown.append(where)
                    elif None in counts:
                        known.append(f"{where} ({point.seeds})")
                    elif self.partial(point):
                        exceptions.append(f"{where} ({point.seeds})")
                    else:
                        known.append(where)

            if known and None in counts:
                sentences.append(
                    f"The {subject}'s contributing seed counts were "
                    f"{oxford(known)}."
                )
            elif known:
                qualifier = " with recorded counts" if unknown else ""
                exception = f" except {oxford(exceptions)}" if exceptions else ""
                sentences.append(
                    f"The {subject}'s means{qualifier} include {full}{exception}."
                )
            elif exceptions:
                sentences.append(
                    f"The {subject}'s contributing seed counts were "
                    f"{oxford(exceptions)}."
                )

            if unknown:
                if known or exceptions:
                    sentences.append(
                        f"The {subject}'s seed counts are unknown for "
                        f"{oxford(unknown)}."
                    )
                else:
                    sentences.append(
                        "This sweep did not record the seeds behind "
                        f"the {subject}'s means."
                    )

        return " ".join(sentences)

    def series(
        self,
        statistic : str,
        flight    : str = "flocking"
    ) -> tuple[SweepPoint, ...]:
        """
        Reads the summary points recorded for `statistic` under `flight`.
        """
        return self.statistics.get(statistic, {}).get(flight, ())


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


def steady(points: Sequence[SweepPoint], digits: int = 2) -> bool:
    """
    Checks whether every reading has the same displayed value.
    """
    return len({f"{point.mean:.{digits}f}" for point in points}) == 1
