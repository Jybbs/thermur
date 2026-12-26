"""
Holds `Calibration`, the gradient-free fit of a few component parameters
against the polarization and nearest-neighbor distance norms through SciPy's
`differential_evolution`, checked on held-out statistics across flock sizes
that the search never saw, which the `calibration` and `reduced_calibration`
steps read.
"""

from collections.abc import Mapping, Sequence
from equinox         import tree_at
from jax             import Array, jit, vmap
from jax.numpy       import asarray as jarray, linalg as jlinalg
from jax.random      import key as seeded, split
from math            import inf, nan, sqrt
from numpy           import (
    asarray,
    full,
    isfinite,
    linalg,
    ndarray,
    newaxis,
    take_along_axis
)
from numpy.random   import default_rng
from pydantic       import BaseModel, Field, TypeAdapter, ValidationError, model_validator
from scipy.optimize import OptimizeResult, differential_evolution
from scipy.stats    import linregress, t as student_t
from typing         import Annotated, Self
from xarray         import DataTree, Dataset

from thermur.controller.schemas  import Composite, nearest, unit
from thermur.environment.air     import Air
from thermur.environment.schemas import Count, Positive
from thermur.metrics.flight      import Flight, kept, opened
from thermur.metrics.norms       import Norms
from thermur.pipeline.settings   import Settings

TARGETS = frozenset({"polarization", "spacing_m"})
"""
The norm names the vectorized search objective computes directly from a
candidate generation's flights.
"""


class Calibration(
    BaseModel,
    extra                    = "forbid",
    frozen                   = True,
    use_attribute_docstrings = True
):
    """
    The parameters, the targets, the held-out statistics, and the search
    budget calibrating the composite in still air at one flock size with
    seven topological neighbors, then checking the fitted composite on
    held-out statistics across flock sizes.
    """

    confidence: Annotated[float, Field(gt=0, lt=1)] = 0.95
    """
    The confidence level of the `linregress` interval on the slope of the
    speed correlation's zero against the flock's extent.
    """

    drones: Count = 100
    """
    The flock size each candidate flies at during the search, in drones.
    """

    duration_s: Positive = 120.0
    """
    The length of each candidate's flight during the search, and of each
    held-out flight, in seconds.
    """

    fields: tuple[str, ...] = (
        "cohesion.weight_m_s2", "coupling.coupling_per_s",
        "noise.amplitude", "speed.relaxation_s"
    )
    """
    The component parameters the search fits, each named as `<slot>.<field>`.
    """

    generations: Count = 8
    """
    The greatest number of generations `differential_evolution` runs.
    """

    held_out: tuple[str, ...] = ("border_density", "speed_correlation_ratio")
    """
    The statistics held out of the search and checked on the fitted
    composite.
    """

    held_out_seeds: Count = 4
    """
    The launches each held-out size flies together under `vmap`.
    """

    held_out_sizes: tuple[Count, ...] = (30, 100, 300, 1000)
    """
    The flock sizes the held-out statistics are measured across.
    """

    neighbors: Count = 7
    """
    The topological neighbors each drone senses during the search and the
    held-out flights, held at the starling count.
    """

    population: Count = 4
    """
    The population multiplier `differential_evolution` takes as `popsize`,
    flying `population * len(fields)` candidates, and never fewer than
    five, in one `vmap` per generation.
    """

    seeds: Count = 4
    """
    The launches each candidate flies together under `vmap` during the
    search.
    """

    targets: tuple[str, ...] = ("polarization", "spacing_m")
    """
    The norms the search minimizes the root-mean-square normalized
    departure from.
    """

    tolerance: Positive = 0.01
    """
    The relative tolerance on the population's objective spread at which
    `differential_evolution` stops early.
    """

    def applied(
        self,
        settings : Settings,
        values   : Mapping[str, float] | Sequence[float]
    ) -> Settings:
        """
        Builds validated settings with each field in `fields` set to its
        value in `values`.

        Args:
            settings: The baseline settings whose fitted fields are
                      replaced.
            values: One value per entry in `fields`, either as a mapping
                    keyed by `<slot>.<field>` or in the order of `fields`.

        Raises:
            ValueError: Where `values` does not match `fields`, or where the
                        resulting settings fail validation.
        """
        if isinstance(values, Mapping):
            ordered = [float(values[path]) for path in self.fields]
        else:
            if len(values) != len(self.fields):
                raise ValueError(
                    f"Expected {len(self.fields)} fitted values, got {len(values)}"
                )
            ordered = [float(value) for value in values]

        grouped: dict[str, dict[str, float]] = {}
        for path, value in zip(self.fields, ordered, strict=True):
            slot, name = path.split(".")
            grouped.setdefault(slot, {})[name] = value

        data = settings.model_dump()
        for slot, changes in grouped.items():
            data[slot] = data[slot] | changes
        return Settings.model_validate(data)

    def bounds(self, settings: Settings) -> list[tuple[float, float]]:
        """
        Reads the `(low, high)` bound of each field in `fields` from the
        bound that field declares on its component in `settings`.

        Raises:
            ValueError: Where a field names no slot or field on `settings`,
                        or where its schema lacks a finite lower or upper
                        bound.
        """
        limits: list[tuple[float, float]] = []
        for path in self.fields:
            slot, name = path.split(".")
            if not hasattr(settings, slot):
                raise ValueError(f"Settings declares no slot `{slot}`")
            component  = getattr(settings, slot)
            properties = TypeAdapter(type(component)).json_schema().get(
                "properties",
                {}
            )
            if name not in properties:
                raise ValueError(
                    f"`{type(component).__name__}` declares no field `{name}`"
                )
            declared = properties[name]
            low      = declared.get("minimum", declared.get("exclusiveMinimum"))
            high     = declared.get("maximum", declared.get("exclusiveMaximum"))
            if low is None or high is None:
                raise ValueError(
                    f"`{path}` must declare both a lower and an upper bound"
                )
            limits.append((float(low), float(high)))

        return limits

    def defaults(self, settings: Settings) -> ndarray:
        """
        Reads the current value of each field in `fields` from `settings`.
        """
        return asarray(
            [
                float(getattr(getattr(settings, slot), name))
                for slot, name in (path.split(".") for path in self.fields)
            ],
            dtype = float
        )

    def evaluated(self, calibrated: Settings) -> dict[int, Dataset]:
        """
        Flies `calibrated` through still air across `held_out_sizes` with
        `held_out_seeds` launches each and returns each size's still-air
        statistics.
        """
        air       = Air.still()
        composite = Composite.from_settings(calibrated)
        tables: dict[int, Dataset] = {}
        for size in sorted(set(self.held_out_sizes)):
            run = calibrated.plan.changed(
                drones     = size,
                duration_s = self.duration_s,
                neighbors  = self.neighbors,
                seeds      = self.held_out_seeds
            )
            stats        = Flight.flown(air, composite, run).still_statistics
            tables[size] = stats.assign(
                speed_correlation_m = (
                    "seed",
                    asarray(stats["extent_m"])
                    * asarray(stats["speed_correlation_ratio"])
                )
            ).assign_attrs(drones=size, duration_s=run.duration_s)

        return tables

    def fitted(self, settings: Settings) -> Settings:
        """
        Fits the parameters in `fields` through `differential_evolution` and
        returns the calibrated settings.
        """
        return self.applied(settings, self.searched(settings).x)

    def flown(self, settings: Settings) -> DataTree:
        """
        Runs the gradient-free calibration against `targets`, checks the
        fitted composite on `held_out` across `held_out_sizes`, and returns
        a tree holding the fitted values, the target readings at `drones`,
        the held-out flights by size, and the acceptance verdict.
        """
        norms      = Norms.shipped()
        bounds     = self.bounds(settings)
        result     = self.searched(settings)
        calibrated = self.applied(settings, result.x)
        held       = self.evaluated(calibrated)
        checked    = self.verdict(held, confidence=self.confidence)
        if self.drones in held and self.held_out_seeds == self.seeds:
            fitted_at = held[self.drones]
        else:
            run = calibrated.plan.changed(
                drones     = self.drones,
                duration_s = self.duration_s,
                neighbors  = self.neighbors,
                seeds      = self.seeds
            )
            fitted_at = Flight.flown(
                Air.still(),
                Composite.from_settings(calibrated),
                run
            ).still_statistics

        target_means  = []
        target_errors = []
        for name in self.targets:
            series = asarray(fitted_at[name], dtype=float)
            finite = series[isfinite(series)]
            target_means.append(float(finite.mean()) if finite.size else nan)
            target_errors.append(
                float(finite.std(ddof=1) / sqrt(finite.size))
                if finite.size > 1 else nan
            )

        population_size = (
            len(result.population)
            if hasattr(result, "population") and result.population is not None
            else self.population * len(self.fields)
        )
        summary = Dataset(
            {
                "default"       : ("field", self.defaults(settings)),
                "fitted"        : ("field", asarray(result.x, dtype=float)),
                "high"          : ("field", asarray([hi for _, hi in bounds])),
                "low"           : ("field", asarray([lo for lo, _ in bounds])),
                "target_error"  : ("target", asarray(target_errors, dtype=float)),
                "target_mean"   : ("target", asarray(target_means, dtype=float)),
                "target_norm"   : (
                    "target",
                    asarray([norms[name].figure for name in self.targets], dtype=float)
                ),
                "target_spread" : (
                    "target",
                    asarray(
                        [norms[name].spread or 0.0 for name in self.targets],
                        dtype = float
                    )
                )
            },
            attrs = {
                "accepted"             : int(checked["accepted"]),
                "batches"              : int(result.nfev),
                "border_density_error" : float(checked["border_density_error"]),
                "border_density_holds" : int(checked["border_density_holds"]),
                "border_density_mean"  : float(checked["border_density_mean"]),
                "confidence"           : float(self.confidence),
                "correlation_holds"    : int(checked["correlation_holds"]),
                "drones"               : int(self.drones),
                "duration_s"           : float(self.duration_s),
                "evaluations"          : int(result.nfev * population_size),
                "generations"          : int(result.nit),
                "neighbors"            : int(self.neighbors),
                "objective"            : float(result.fun),
                "seed"                 : int(settings.plan.seed),
                "seeds"                : int(self.seeds),
                "slope"                : float(checked["slope"]),
                "slope_error"          : float(checked["slope_error"]),
                "slope_high"           : float(checked["slope_high"]),
                "slope_low"            : float(checked["slope_low"])
            },
            coords = {"field": list(self.fields), "target": list(self.targets)}
        )
        nodes = {"/": summary} | {
            f"held_out/{size}": table for size, table in held.items()
        }
        return DataTree.from_dict(nodes)

    @classmethod
    def read(cls, settings: Settings, tree: DataTree) -> Settings:
        """
        Applies the fitted parameter values recorded in `tree` to
        `settings`.
        """
        fitted = {
            str(name): float(value)
            for name, value in zip(
                tree["field"].values,
                tree["fitted"].values,
                strict = True
            )
        }
        return cls(fields=tuple(fitted)).applied(settings, fitted)

    @classmethod
    def reduced(cls) -> Self:
        """
        Builds a reduced calibration budget that a reviewer runs in minutes,
        fitting the same parameters against the same targets at 30 drones
        over two seeds and checking held-out statistics across 30, 100, and
        300 drones.
        """
        return cls(
            drones         = 30,
            generations    = 3,
            held_out_seeds = 2,
            held_out_sizes = (30, 100, 300),
            population     = 3,
            seeds          = 2
        )

    def searched(self, settings: Settings) -> OptimizeResult:
        """
        Searches the bounded parameter box with SciPy's
        `differential_evolution`, with `polish=False`, `vectorized=True`,
        `updating="deferred"`, and its `rng` drawn from
        `settings.plan.seed`, flying every candidate of a generation across
        `seeds` in one `vmap`.
        """
        defaults = self.defaults(settings)
        norms    = Norms.shipped()
        plan     = settings.plan.changed(
            drones     = self.drones,
            duration_s = self.duration_s,
            neighbors  = self.neighbors,
            seeds      = self.seeds
        )
        air    = Air.still()
        base   = Composite.from_settings(settings.model_copy(update={"plan": plan}))
        keys   = split(seeded(plan.seed), plan.seeds)
        factor = plan.similarity
        first_settled = plan.framed(plan.settled_s)
        parsed        = [tuple(path.split(".")) for path in self.fields]
        slots         = sorted({slot for slot, _ in parsed})
        slot_fields   = {
            slot: [
                (index, name)
                for index, (item_slot, name) in enumerate(parsed)
                if item_slot == slot
            ]
            for slot in slots
        }
        unscaled = {slot: getattr(settings, slot) for slot in slots}

        def build(values: Array) -> Composite:
            """
            Substitutes `values` into `settings`'s slots and scales them by
            `factor`, keeping every substituted leaf traced under `vmap`.
            """
            composite = base
            for slot in slots:
                component = unscaled[slot]
                for index, name in slot_fields[slot]:
                    component = tree_at(
                        lambda item, attr=name: getattr(item, attr),
                        component,
                        values[index]
                    )
                composite = tree_at(
                    lambda held, attr=slot: getattr(held, attr),
                    composite,
                    component.scaled(factor)
                )
            return composite

        def fly_one(values: Array) -> tuple[Array, Array]:
            """
            Flies one candidate across `seeds` and returns each seed's
            settled polarization and last ten frames' positions.
            """
            composite = build(values)

            def fly_seed(key: Array) -> tuple[Array, Array]:
                """
                Flies one seed under `composite`.
                """
                _, frames = kept(
                    air       = air,
                    composite = composite,
                    count     = plan.frames,
                    first     = 0,
                    key       = key,
                    plan      = plan,
                    state     = opened(composite, key, plan),
                    turning   = False
                )
                settled = frames.velocities[first_settled:]
                return (
                    jlinalg.norm(unit(settled).mean(-2), axis=-1).mean(),
                    frames.positions[-10:]
                )

            return vmap(fly_seed)(keys)

        batched = jit(vmap(fly_one))

        def objective(population: ndarray) -> ndarray:
            """
            Evaluates one generation of candidates laid out as `(n_fields,
            n_candidates)` in one `vmap`, returning the root-mean-square
            normalized departure from `targets` for each valid candidate
            and `inf` for any candidate failing `Settings` validation or
            yielding non-finite statistics.
            """
            candidates = asarray(population, dtype=float).T
            valid      = []
            safe       = candidates.copy()
            for row, vector in enumerate(candidates):
                try:
                    self.applied(settings, vector)
                    valid.append(True)
                except (ValidationError, ValueError):
                    valid.append(False)
                    safe[row] = defaults

            pols, positions = batched(jarray(safe, dtype="float32"))
            measured        = {"polarization": asarray(pols, dtype=float).mean(1)}
            if "spacing_m" in self.targets:
                held     = asarray(positions, dtype=float)
                finite   = isfinite(held).all((1, 2, 3, 4))
                clouds   = held[finite]
                indices  = nearest(1, clouds)[..., newaxis]
                spots    = take_along_axis(clouds[..., newaxis, :, :], indices, axis=-2)
                spacings = linalg.norm(
                    spots - clouds[..., newaxis, :],
                    axis = -1
                )[..., 0].mean((2, 3))
                measured["spacing_m"]         = full(len(candidates), nan)
                measured["spacing_m"][finite] = spacings.mean(1)

            scores = full(len(candidates), inf, dtype=float)
            for row, ok in enumerate(valid):
                if not ok:
                    continue
                residuals = []
                for name in self.targets:
                    value = float(measured[name][row])
                    if not isfinite(value):
                        residuals = []
                        break
                    norm  = norms[name]
                    scale = norm.spread or abs(norm.figure)
                    residuals.append(((value - norm.figure) / scale) ** 2)
                if residuals:
                    scores[row] = sqrt(sum(residuals) / len(residuals))

            return scores

        return differential_evolution(
            objective,
            bounds     = self.bounds(settings),
            maxiter    = self.generations,
            polish     = False,
            popsize    = self.population,
            rng        = default_rng(settings.plan.seed),
            tol        = self.tolerance,
            updating   = "deferred",
            vectorized = True
        )

    @model_validator(mode="after")
    def valid(self) -> Self:
        """
        Holds the fitted fields, the targets, the held-out statistics, and
        the flock sizes to non-empty, well-formed declarations.

        Raises:
            ValueError: Where `fields` is empty or holds an entry not
                        in the form `<slot>.<field>`, where `targets` is
                        empty or names an unknown entry, where `held_out`
                        names any set but the two statistics `verdict`
                        checks, where any flock size holds no more drones
                        than `neighbors`, or where fewer than two distinct
                        held-out sizes are given.
        """
        if not self.fields:
            raise ValueError("Calibration requires at least one fitted field")
        for path in self.fields:
            parts = path.split(".")
            if len(parts) != 2 or not all(parts):
                raise ValueError(
                    f"Fitted field `{path}` must take the form `<slot>.<field>`"
                )
        if not self.targets:
            raise ValueError("Calibration requires at least one target norm")
        unknown_targets = set(self.targets) - TARGETS
        if unknown_targets:
            names = ", ".join(sorted(unknown_targets))
            raise ValueError(f"Unsupported calibration target(s): {names}")
        if set(self.held_out) != {"border_density", "speed_correlation_ratio"}:
            raise ValueError(
                "`held_out` must name `border_density` and "
                "`speed_correlation_ratio`, the two statistics `verdict` checks"
            )
        if self.drones <= self.neighbors:
            raise ValueError(
                f"A calibration flock of {self.drones} leaves too few drones for "
                f"{self.neighbors} neighbors each"
            )
        if min(self.held_out_sizes) <= self.neighbors:
            raise ValueError(
                f"Held-out flock size {min(self.held_out_sizes)} leaves too few "
                f"drones for {self.neighbors} neighbors each"
            )
        if len(set(self.held_out_sizes)) < 2:
            raise ValueError(
                "Held-out evaluation requires at least two distinct flock sizes"
            )
        return self

    @staticmethod
    def verdict(
        held_out   : Mapping[int, Dataset],
        *,
        confidence : float = 0.95
    ) -> dict[str, bool | float]:
        """
        Checks the two held-out starling norms on `held_out`:

        - The `linregress` interval on the slope of the speed correlation's
          zero against the flock's extent holds the 0.36 starling norm
        - The border is denser than the center (`border_density > 1`, so
          the nearest-neighbor distance grows from the border to the
          center) at every held-out flock size

        Args:
            held_out: Each held-out size's `still_statistics` dataset, keyed
                      by flock size.
            confidence: The confidence level of the `linregress` slope
                        interval.

        Returns:
            The fitted slope, its standard error and interval endpoints,
            the mean and standard error of `border_density`, each check's
            pass flag, and whether the fit is accepted.
        """
        norms   = Norms.shipped()
        extents = []
        zeros   = []
        sizes   = set()
        borders = []
        per_size_borders: list[float] = []

        for size, table in sorted(held_out.items()):
            size_extents = asarray(table["extent_m"], dtype=float)
            size_ratios  = asarray(table["speed_correlation_ratio"], dtype=float)
            for extent, ratio in zip(size_extents, size_ratios, strict=True):
                if isfinite(extent) and isfinite(ratio):
                    extents.append(float(extent))
                    zeros.append(float(extent * ratio))
                    sizes.add(size)

            size_borders = [
                float(value)
                for value in asarray(table["border_density"], dtype=float)
                if isfinite(value)
            ]
            borders.extend(size_borders)
            per_size_borders.append(
                sum(size_borders) / len(size_borders) if size_borders else nan
            )

        if len(extents) >= 3 and len(sizes) >= 2 and asarray(extents).std() > 0:
            fit    = linregress(extents, zeros)
            margin = float(
                student_t.ppf((1 + confidence) / 2, len(extents) - 2) * fit.stderr
            )
            slope             = float(fit.slope)
            slope_error       = float(fit.stderr)
            slope_low         = slope - margin
            slope_high        = slope + margin
            correlation_holds = bool(
                isfinite(margin)
                and slope_low <= norms["speed_correlation_ratio"].figure <= slope_high
            )
        else:
            slope             = nan
            slope_error       = nan
            slope_low         = nan
            slope_high        = nan
            correlation_holds = False

        border_array = asarray(borders, dtype=float)
        border_mean  = float(border_array.mean()) if border_array.size else nan
        border_error = (
            float(border_array.std(ddof=1) / sqrt(border_array.size))
            if border_array.size > 1 else nan
        )
        border_norm  = norms["border_density"]
        border_holds = bool(
            per_size_borders
            and all(
                isfinite(value) and border_norm.holds(value)
                for value in per_size_borders
            )
        )
        return {
            "accepted"             : correlation_holds and border_holds,
            "border_density_error" : border_error,
            "border_density_holds" : border_holds,
            "border_density_mean"  : border_mean,
            "correlation_holds"    : correlation_holds,
            "slope"                : slope,
            "slope_error"          : slope_error,
            "slope_high"           : slope_high,
            "slope_low"            : slope_low
        }
