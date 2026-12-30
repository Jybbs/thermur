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
from math            import inf, nan
from numpy           import (
    asarray,
    full,
    isfinite,
    linalg,
    ndarray,
    newaxis,
    sqrt,
    take_along_axis,
    where
)
from numpy.random   import SeedSequence, default_rng
from pydantic       import BaseModel, Field, TypeAdapter, model_validator
from scipy.optimize import OptimizeResult, differential_evolution
from scipy.stats    import linregress, sem, t as student_t
from typing         import Annotated, Self
from xarray         import DataTree, Dataset

from thermur.controller.schemas  import Composite, nearest, unit
from thermur.environment.air     import Air
from thermur.environment.schemas import Count, Positive
from thermur.metrics.flight      import Flight, kept, opened
from thermur.metrics.norms       import Norms
from thermur.metrics.sweep       import measured_mean
from thermur.pipeline.settings   import Settings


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

    @property
    def pairs(self) -> list[list[str]]:
        """
        Splits each entry of `fields` into its slot and its field name.
        """
        return [path.split(".") for path in self.fields]

    def applied(self, settings: Settings, values: Sequence[float]) -> Settings:
        """
        Builds validated settings with each field in `fields` set to its
        value in `values`.

        Args:
            settings: The baseline settings whose fitted fields are
                      replaced.
            values: One value per entry in `fields`, in the order of
                    `fields`.

        Raises:
            ValueError: Where `values` does not match `fields`, or where the
                        resulting settings fail validation.
        """
        if len(values) != len(self.fields):
            raise ValueError(
                f"Expected {len(self.fields)} fitted values, got {len(values)}"
            )

        data = settings.model_dump()
        for (slot, name), value in zip(self.pairs, values, strict=True):
            data[slot][name] = float(value)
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
        for slot, name in self.pairs:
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
                    f"`{slot}.{name}` must declare both a lower and an upper bound"
                )
            limits.append((float(low), float(high)))

        return limits

    def defaults(self, settings: Settings) -> ndarray:
        """
        Reads the current value of each field in `fields` from `settings`.
        """
        return asarray(
            [getattr(getattr(settings, slot), name) for slot, name in self.pairs],
            dtype = float
        )

    def evaluated(self, calibrated: Settings) -> dict[int, Dataset]:
        """
        Flies `calibrated` through still air across `held_out_sizes` with
        `held_out_seeds` launches each and returns each size's still-air
        statistics.
        """
        tables: dict[int, Dataset] = {}
        for size in sorted(set(self.held_out_sizes)):
            stats        = self.still(calibrated, size, self.held_out_seeds)
            tables[size] = stats.assign(
                speed_correlation_m = (
                    "seed",
                    stats["extent_m"].values * stats["speed_correlation_ratio"].values
                )
            ).assign_attrs(drones=size, duration_s=self.duration_s)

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
        limits     = asarray(self.bounds(settings))  # (n_fields, 2)
        result     = self.searched(settings)
        calibrated = self.applied(settings, result.x)
        held       = self.evaluated(calibrated)
        fitted_at  = (
            held[self.drones]
            if self.drones in held and self.held_out_seeds == self.seeds
            else self.still(calibrated, self.drones, self.seeds)
        )
        target_mean, target_error = asarray(
            [mean_and_error(fitted_at[name].values) for name in self.targets]
        ).T

        summary = Dataset(
            {
                "default"       : ("field", self.defaults(settings)),
                "fitted"        : ("field", result.x),
                "high"          : ("field", limits[:, 1]),
                "low"           : ("field", limits[:, 0]),
                "target_error"  : ("target", target_error),
                "target_mean"   : ("target", target_mean),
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
                name: int(value) if isinstance(value, bool) else value
                for name, value in self.verdict(held).items()
            } | {
                "batches"     : result.nfev,
                "confidence"  : self.confidence,
                "drones"      : self.drones,
                "duration_s"  : self.duration_s,
                "evaluations" : result.nfev * len(result.population),
                "generations" : result.nit,
                "neighbors"   : self.neighbors,
                "objective"   : float(result.fun),
                "seed"        : settings.plan.seed,
                "seeds"       : self.seeds
            },
            coords = {"field": list(self.fields), "target": list(self.targets)}
        )
        nodes = {"/": summary} | {
            f"held_out/{size}": table for size, table in held.items()
        }
        return DataTree.from_dict(nodes)

    @classmethod
    def reduced(cls) -> Self:
        """
        Builds a reduced calibration budget that runs in minutes, fitting
        the same parameters against the same targets at 30 drones over
        two seeds and checking held-out statistics across 30, 100, and 300
        drones.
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

        Raises:
            RuntimeError: Where no candidate reached a finite objective.
        """
        settings      = self.sized(settings, drones=self.drones, seeds=self.seeds)
        defaults      = self.defaults(settings)
        norms         = Norms.shipped()
        plan          = settings.plan
        air           = Air.still()
        base          = Composite.from_settings(settings)
        keys          = split(seeded(plan.seed), plan.seeds)
        factor        = plan.similarity
        first_settled = plan.framed(plan.settled_s)
        unscaled      = {slot: getattr(settings, slot) for slot, _ in self.pairs}
        if "roost" in unscaled and settings.roost.height_m is None:
            unscaled["roost"] = tree_at(
                lambda roost: roost.height_m,
                unscaled["roost"],
                plan.height_m,
                is_leaf = lambda leaf: leaf is None
            )

        def build(values: Array) -> Composite:
            """
            Substitutes `values` into `settings`'s slots and scales them by
            `factor`, keeping every substituted leaf traced under `vmap`.
            """
            fitted = dict(unscaled)
            for index, (slot, name) in enumerate(self.pairs):
                fitted[slot] = tree_at(
                    lambda item, attr=name: getattr(item, attr),
                    fitted[slot],
                    values[index]
                )
            composite = base
            for slot, component in fitted.items():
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
                    turning   = True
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
                except ValueError:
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

            departures = asarray(
                [
                    (measured[name] - norms[name].figure)
                    / (norms[name].spread or abs(norms[name].figure))
                    for name in self.targets
                ]
            )  # (n_targets, n_candidates)
            scores = sqrt((departures**2).mean(0))
            return where(asarray(valid) & isfinite(scores), scores, inf)

        seed = (
            plan.seed if plan.seed >= 0
            else SeedSequence(-plan.seed, spawn_key=(1,))
        )
        result = differential_evolution(
            objective,
            bounds     = self.bounds(settings),
            maxiter    = self.generations,
            polish     = False,
            popsize    = self.population,
            rng        = default_rng(seed),
            tol        = self.tolerance,
            updating   = "deferred",
            vectorized = True
        )
        if not isfinite(result.fun):
            raise RuntimeError("Calibration found no candidate with a finite objective")
        return result

    def sized(self, settings: Settings, *, drones: int, seeds: int) -> Settings:
        """
        Validates the settings for a search or held-out flight, including
        the radio's capacity for the calibration's neighbor count.
        """
        plan = settings.plan.changed(
            drones     = drones,
            duration_s = self.duration_s,
            neighbors  = self.neighbors,
            seeds      = seeds
        )
        return Settings.model_validate(settings.model_dump() | {"plan": plan})

    def still(self, calibrated: Settings, drones: int, seeds: int) -> Dataset:
        """
        Flies `calibrated` through still air at `drones` over `seeds`
        launches, for `duration_s` with `neighbors` sensed by each drone,
        and reads the flight's still-air statistics.
        """
        settings = self.sized(calibrated, drones=drones, seeds=seeds)
        return Flight.flown(
            Air.still(),
            Composite.from_settings(settings),
            settings.plan
        ).still_statistics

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
        unknown_targets = set(self.targets) - {"polarization", "spacing_m"}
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

    def verdict(self, held_out: Mapping[int, Dataset]) -> dict[str, bool | float]:
        """
        Checks the two held-out starling norms on `held_out`:

        - The `linregress` interval at `confidence` on the slope of the
          speed correlation's zero against the flock's extent holds the 0.36
          starling norm
        - The border is denser than the center (`border_density > 1`, so
          the nearest-neighbor distance grows from the border to the
          center) at every held-out flock size

        Args:
            held_out: Each held-out size's `still_statistics` dataset, keyed
                      by flock size.

        Returns:
            The fitted slope, its standard error and interval endpoints,
            the mean and standard error of `border_density`, each check's
            pass flag, and whether the fit is accepted.
        """
        norms   = Norms.shipped()
        borders = {
            size: table["border_density"].values for size, table in held_out.items()
        }
        points = [
            (size, extent, extent * ratio)
            for size, table in sorted(held_out.items())
            for extent, ratio in zip(
                table["extent_m"].values,
                table["speed_correlation_ratio"].values,
                strict = True
            )
            if isfinite((extent, ratio)).all()
        ]
        sizes, extents, zeros = asarray(points, dtype=float).reshape(-1, 3).T

        slope = slope_error = margin = nan
        if extents.size >= 3 and len(set(sizes)) >= 2 and extents.std() > 0:
            fit         = linregress(extents, zeros)
            slope       = float(fit.slope)
            slope_error = float(fit.stderr)
            margin      = float(
                student_t.ppf((1 + self.confidence) / 2, extents.size - 2) * slope_error
            )

        slope_low         = slope - margin
        slope_high        = slope + margin
        correlation_holds = bool(
            isfinite(margin)
            and slope_low <= norms["speed_correlation_ratio"].figure <= slope_high
        )
        border_mean, border_error = mean_and_error(
            readings = asarray(
                [value for readings in borders.values() for value in readings]
            )
        )
        border_holds = bool(borders) and all(
            norms["border_density"].holds(measured_mean(readings))
            for readings in borders.values()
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


def mean_and_error(readings: ndarray) -> tuple[float, float]:
    """
    Averages the finite entries of `readings` and measures the standard
    error of that mean, which is `nan` for fewer than two finite entries.
    """
    finite = readings[isfinite(readings)]
    return measured_mean(finite), float(sem(finite)) if finite.size > 1 else nan
