"""
Pins `Calibration`, meaning the bounds it reads from each fitted field's
declaration, the gradient-free vectorized `differential_evolution` search
it runs with a seeded RNG, the held-out acceptance test on the speed
correlation slope and border spacing, its `fitted` and `flown` methods, and
its reduced budget.
"""

from collections.abc import Callable
from common.drones   import short
from jax.numpy       import arange, isclose, ones, where, zeros
from math            import inf, isfinite, isnan, sqrt
from numpy           import array, asarray, full, nan, ndarray
from numpy.random    import Generator, default_rng
from numpy.testing   import assert_allclose
from pathlib         import Path
from pydantic        import ValidationError
from pytest          import MonkeyPatch, mark, param, raises
from scipy.optimize  import OptimizeResult
from scipy.stats     import sem, t
from types           import SimpleNamespace
from unittest.mock   import create_autospec
from xarray          import Dataset, open_datatree

from thermur.controller.components import Home
from thermur.controller.schemas    import Radio
from thermur.metrics               import calibration as module
from thermur.metrics.calibration   import Calibration
from thermur.metrics.flight        import Flight
from thermur.pipeline.settings     import Settings


def test_calibration_applied_replaces_fitted_fields_and_validates():
    """
    Asserts that `applied` builds validated settings carrying the new values
    while leaving other fields unchanged, and rejects wrong lengths or
    values outside a bound.
    """
    settings = Settings()
    cal      = Calibration()
    applied  = cal.applied(settings, (15.0, 1.5, 1.2, 2.5))

    assert applied.cohesion.weight_m_s2 == 15.0
    assert applied.coupling.coupling_per_s == 1.5
    assert applied.noise.amplitude == 1.2
    assert applied.speed.relaxation_s == 2.5
    assert applied.cohesion.sphere_m == settings.cohesion.sphere_m

    with raises(ValueError, match="Expected 4 fitted values"):
        cal.applied(settings, (1.0, 2.0))
    with raises(ValidationError):
        cal.applied(settings, (15.0, 1.5, 1.2, 0.0))
    with raises(ValidationError):
        cal.applied(settings, (15.0, 99.0, 1.2, 2.5))


def test_calibration_flown_writes_a_tree_that_round_trips_through_netcdf(
    monkeypatch : MonkeyPatch,
    tmp_path    : Path
):
    """
    Asserts that `flown` records fitted values, bounds, targets, held-out
    statistics by size, and the verdict in a `DataTree` that round-trips
    through NetCDF4.
    """
    settings = Settings(plan=short())
    cal      = Calibration(
        drones         = 30,
        duration_s     = 2.0,
        generations    = 2,
        held_out_seeds = 3,
        held_out_sizes = (30, 100),
        population     = 2,
        seeds          = 3
    )
    fitted_x = array([18.0, 2.5, 1.1, 1.8])
    monkeypatch.setattr(
        Calibration,
        "searched",
        lambda self, s: OptimizeResult(
            fun        = 0.05,
            nfev       = 3,
            nit        = 2,
            population = full((8, 4), 1.0),
            success    = True,
            x          = fitted_x
        )
    )
    monkeypatch.setattr(
        Flight,
        "flown",
        lambda air, composite, run: SimpleNamespace(
            still_statistics = Dataset(
                {
                    "extent_m"                : (
                        "seed",
                        run.drones * array([5.0, 5.1, 5.2])
                    ),
                    "polarization"            : ("seed", array([0.95, 0.96, 0.97])),
                    "spacing_difference_m"    : ("seed", array([1.2, 1.3, 1.4])),
                    "spacing_m"               : ("seed", array([20.0, 21.0, 22.0])),
                    "speed_correlation_m"     : (
                        "seed",
                        run.drones * array([5.0, 5.1, 5.2]) * 0.36
                    ),
                    "speed_correlation_ratio" : ("seed", full(run.seeds, 0.3))
                }
            )
        )
    )

    path = tmp_path / "calibration.nc"
    cal.flown(settings).to_netcdf(path, auto_complex=True, engine="netcdf4")
    reloaded = open_datatree(path, auto_complex=True, engine="netcdf4")

    assert reloaded.attrs["accepted"] == 1
    assert reloaded.attrs["batches"] == 3
    assert reloaded.attrs["evaluations"] == 24
    assert set(reloaded["held_out"].children) == {"100", "30"}
    assert_allclose(reloaded["fitted"].values, fitted_x)
    assert_allclose(reloaded["target_error"].values, array([0.01, 1.0]) / sqrt(3))
    assert_allclose(
        reloaded.attrs["spacing_difference_error_m"],
        sem([1.2, 1.3, 1.4] * 2, ddof=1)
    )
    assert_allclose(reloaded["target_mean"].values, [0.96, 21.0])
    assert_allclose(
        reloaded["held_out/30"]["speed_correlation_m"].values,
        30 * array([5.0, 5.1, 5.2]) * 0.36
    )
    assert tuple(reloaded["field"].values) == cal.fields


@mark.parametrize(
    "changes",
    [
        param({"drones": 20}, id="size-not-held-out"),
        param({"seeds": 3}, id="seeds-differ")
    ]
)
def test_calibration_flown_flies_its_targets_where_no_held_out_flight_matches(
    changes     : dict[str, int],
    monkeypatch : MonkeyPatch
):
    """
    Asserts that `flown` reads the targets from a flight at `drones` and
    `seeds` where `held_out_sizes` leaves out that size or `held_out_seeds`
    differs from `seeds`.
    """
    cal = Calibration(
        **{"drones": 30, "seeds": 2} | changes,
        held_out_seeds = 2,
        held_out_sizes = (30, 100)
    )
    monkeypatch.setattr(
        Calibration,
        "searched",
        lambda self, s: OptimizeResult(
            fun        = 0.05,
            nfev       = 3,
            nit        = 2,
            population = full((8, 4), 1.0),
            x          = array([18.0, 2.5, 1.1, 1.8])
        )
    )
    monkeypatch.setattr(
        Flight,
        "flown",
        lambda air, composite, run: SimpleNamespace(
            still_statistics = Dataset(
                {
                    name: ("seed", full(run.seeds, float(run.drones * run.seeds)))
                    for name in (
                        "extent_m", "polarization", "spacing_difference_m",
                        "spacing_m", "speed_correlation_m"
                    )
                }
            )
        )
    )

    tree = cal.flown(Settings(plan=short()))

    assert_allclose(tree["target_mean"].values, cal.drones * cal.seeds)


@mark.parametrize(
    ("changes", "match"),
    [
        param({"fields": ()}, "at least one fitted field", id="empty-fields"),
        param({"fields": ("coupling",)}, "<slot>.<field>", id="malformed-field"),
        param({"targets": ()}, "at least one target", id="empty-targets"),
        param(
            {"targets": ("border_density",)},
            "Unsupported calibration target",
            id = "unsupported-target"
        ),
        param({"held_out": ()}, "`held_out` must name", id="empty-held-out"),
        param(
            {"held_out": ("spacing_difference_m",)},
            "`held_out` must name",
            id = "one-held-out"
        ),
        param(
            {
                "held_out": (
                    "spacing_difference_m", "speed_correlation_m", "wave_speed_m_s"
                )
            },
            "`held_out` must name",
            id = "unchecked-held-out"
        ),
        param({"drones": 7, "neighbors": 7}, "leaves too few drones", id="small-fit"),
        param(
            {"neighbors": 7, "held_out_sizes": (7, 20)},
            "Held-out flock size",
            id = "small-held-out"
        ),
        param(
            {"held_out_sizes": (30, 30)},
            "at least two distinct",
            id = "one-held-out-size"
        )
    ]
)
def test_calibration_validates_its_declarations(
    changes : dict[str, object],
    match   : str
):
    """
    Asserts that `Calibration` rejects empty or malformed fields,
    unsupported targets, held-out statistics other than the two `verdict`
    checks, flock sizes not exceeding `neighbors`, and fewer than two
    held-out sizes.
    """
    with raises(ValidationError, match=match):
        Calibration(**changes)


def test_calibration_passes_gradient_free_vectorized_options_and_seeded_rng(
    monkeypatch: MonkeyPatch
):
    """
    Asserts that `searched` calls SciPy's `differential_evolution` with
    `polish=False`, `vectorized=True`, `updating="deferred"`, bounds
    read from each fitted field, and a NumPy `Generator` seeded from
    `settings.plan.seed`, and that the vectorized objective scores an
    invalid candidate as `inf` while evaluating valid candidates in one
    batch.
    """
    settings = Settings(plan=short().changed(drones=12, seed=7, seeds=1))
    cal      = Calibration(
        drones         = 10,
        duration_s     = 1.5,
        generations    = 2,
        held_out_seeds = 1,
        held_out_sizes = (10, 12),
        population     = 2,
        seeds          = 1
    )
    recorded: dict[str, object] = {}

    def fake_de(
        func     : Callable[[ndarray], ndarray],
        **kwargs : object
    ) -> OptimizeResult:
        """
        Records the search options and scores one invalid candidate beside a
        valid one.
        """
        recorded["kwargs"] = kwargs
        trial              = array(
            [
                [12.5, 10.0],
                [0.904, 1.5],
                [2.455, 1.0],
                [0.0, 1.0]
            ]
        )
        recorded["scores"] = func(trial)
        return OptimizeResult(
            fun        = float(recorded["scores"][1]),
            nfev       = 1,
            nit        = 1,
            population = trial.T,
            success    = True,
            x          = trial[:, 1]
        )

    monkeypatch.setattr(module, "differential_evolution", fake_de)

    fitted = cal.fitted(settings)

    kwargs = recorded["kwargs"]
    assert kwargs["bounds"] == cal.bounds(settings)
    assert kwargs["maxiter"] == 2
    assert kwargs["polish"] is False
    assert kwargs["popsize"] == 2
    assert kwargs["tol"] == cal.tolerance
    assert kwargs["updating"] == "deferred"
    assert kwargs["vectorized"] is True
    assert isinstance(kwargs["rng"], Generator)
    assert kwargs["rng"].bit_generator.state == default_rng(7).bit_generator.state
    scores = recorded["scores"]
    assert scores[0] == inf
    assert isfinite(scores[1])
    assert fitted.coupling.coupling_per_s == 1.5
    assert fitted.noise.amplitude == 1.0


def test_calibration_reads_bounds_from_each_fitted_field():
    """
    Asserts that `bounds` reads each fitted field's declared lower and upper
    bounds from its component on `settings`, exclusive bounds included, and
    refuses an unknown slot, an unknown field, or a field declaring no upper
    bound.
    """
    settings = Settings()

    assert Calibration().bounds(settings) == [
        (0.0, 50.0),
        (0.0, 10.0),
        (0.0, 10.0),
        (0.0, 10.0)
    ]
    assert Calibration(fields=("roost.free_share",)).bounds(settings) == [(0.0, 1.0)]

    with raises(ValueError, match="no slot"):
        Calibration(fields=("missing.weight",)).bounds(settings)
    with raises(ValueError, match="no field"):
        Calibration(fields=("coupling.missing",)).bounds(settings)
    with raises(ValueError, match="lower and an upper bound"):
        Calibration(fields=("contact.weight_m_s2",)).bounds(settings)


def test_calibration_rejects_a_radio_too_small_for_its_neighbor_count():
    """
    Asserts that both the search and held-out flights reject a radio that
    holds enough senders for the original plan but too few for calibration.
    """
    settings = Settings(plan=short(neighbors=3), radio=Radio(slots=3))
    cal      = Calibration()
    message  = "3 senders holds too few for 7 neighbors"

    with raises(ValidationError, match=message):
        cal.searched(settings)
    with raises(ValidationError, match=message):
        cal.still(settings, drones=30, seeds=2)


def test_reduced_calibration_holds_seven_neighbors_on_a_smaller_budget():
    """
    Asserts that `Calibration.reduced()` keeps seven topological neighbors,
    the same fitted fields and targets, and a smaller search and held-out
    budget than the full `Calibration()`.
    """
    full_cal    = Calibration()
    reduced_cal = Calibration.reduced()

    assert reduced_cal.neighbors == 7
    assert reduced_cal.fields == full_cal.fields
    assert reduced_cal.targets == full_cal.targets
    assert reduced_cal.held_out == full_cal.held_out
    assert reduced_cal.drones < full_cal.drones
    assert reduced_cal.generations < full_cal.generations
    assert reduced_cal.seeds < full_cal.seeds


@mark.parametrize("score", [inf, nan])
def test_searched_requires_a_finite_objective(score: float, monkeypatch: MonkeyPatch):
    """
    Rejects an unevaluated fit even when the proposed values pass
    validation.
    """
    settings = Settings(plan=short())
    cal      = Calibration()
    monkeypatch.setattr(
        module,
        "differential_evolution",
        lambda *args, **kwargs: OptimizeResult(
            fun     = score,
            success = False,
            x       = cal.defaults(settings)
        )
    )

    with raises(RuntimeError, match="finite objective"):
        cal.fitted(settings)
    with raises(RuntimeError, match="finite objective"):
        cal.flown(settings)


def test_searched_scales_fitted_components_and_scores_rms_norm_departure(
    monkeypatch: MonkeyPatch
):
    """
    Asserts that the search scales both fitted components before flight and
    scores a fully aligned flock with 12 m spacing against both norms.
    """
    settings = Settings(plan=short())
    cal      = Calibration(
        drones     = 10,
        duration_s = 1.5,
        fields     = ("coupling.coupling_per_s", "noise.amplitude"),
        seeds      = 1
    )
    factor          = settings.plan.similarity
    coupling, noise = 1.5, 2.0

    def fake_kept(**asked: object) -> tuple[None, SimpleNamespace]:
        """
        Sets the velocities to `nan` for any unexpected coupling or noise.
        """
        composite = asked["composite"]
        scaled    = isclose(
            composite.coupling.coupling_per_s,
            coupling / factor
        ) & isclose(
            composite.noise.amplitude, noise / sqrt(factor)
        )
        frames = zeros((asked["count"], cal.drones, 3))
        return None, SimpleNamespace(
            positions  = frames.at[..., 0].set(12.0 * arange(cal.drones)),
            velocities = frames.at[..., 0].set(where(scaled, 1.0, nan))
        )

    monkeypatch.setattr(module, "kept", fake_kept)
    monkeypatch.setattr(
        module,
        "differential_evolution",
        lambda objective, **kwargs: OptimizeResult(
            fun     = objective(array([[coupling], [noise]]))[0],
            success = False
        )
    )

    expected = sqrt((((1.0 - 0.96) / 0.03) ** 2 + ((12.0 - 21.0) / 9.0) ** 2) / 2)
    assert_allclose(cal.searched(settings).fun, expected)


@mark.parametrize(
    (
        "slope_true", "differences", "expected_corr",
        "expected_spacing", "expected_accepted"
    ),
    [
        param(0.36, {100: [1.2, 1.4], 30: [1.3, 1.5]}, True, True, True, id="accepted"),
        param(
            0.15,
            {100: [1.2, 1.4], 30: [1.3, 1.5]},
            False,
            True,
            False,
            id = "low-slope"
        ),
        param(
            0.36,
            {100: [-0.6, -0.7], 30: [1.3, 1.5]},
            True,
            False,
            False,
            id = "dense-core"
        ),
        param(
            0.36,
            {100: [-0.5, 0.5], 30: [1.3, 1.5]},
            True,
            False,
            False,
            id = "equal-spacing"
        ),
        param(
            0.36,
            {100: [nan, nan], 30: [1.3, 1.5]},
            True,
            False,
            False,
            id = "undefined-border"
        ),
        param(
            0.12,
            {100: [-0.4, -0.5], 30: [-0.5, -0.6]},
            False,
            False,
            False,
            id = "both-fail"
        )
    ]
)
def test_verdict_accepts_only_when_both_held_out_norms_hold(
    differences       : dict[int, list[float]],
    expected_accepted : bool,
    expected_corr     : bool,
    expected_spacing  : bool,
    slope_true        : float
):
    """
    Asserts that `verdict` accepts the fit only where the `linregress`
    confidence interval on the speed correlation's zero against extent holds
    0.36 and mean spacing increases inward at every held-out flock size.
    """
    extents = {100: [500.0, 520.0], 30: [200.0, 210.0]}
    held    = {
        size: Dataset(
            {
                "extent_m"             : ("seed", asarray(extents[size])),
                "spacing_difference_m" : ("seed", asarray(differences[size])),
                "speed_correlation_m"  : ("seed", asarray(extents[size]) * slope_true)
            }
        )
        for size in (30, 100)
    }

    checked = Calibration().verdict(held)

    assert checked["correlation_holds"] is expected_corr
    assert checked["spacing_difference_holds"] is expected_spacing
    assert checked["accepted"] is expected_accepted
    assert_allclose(checked["slope"], slope_true, atol=1e-6)


def test_still_matches_roost_height_to_the_raised_launch(monkeypatch: MonkeyPatch):
    """
    Asserts that the default roost follows the raised launch of a large
    flock even when the original plan specifies a smaller flock.
    """
    settings = Settings(plan=short())
    flown    = create_autospec(Flight.flown)
    monkeypatch.setattr(Flight, "flown", flown)

    Calibration().still(settings, drones=2000, seeds=1)

    _, composite, run = flown.call_args.args
    assert run.height_m > settings.plan.height_m
    assert composite.roost.height_m == run.height_m


@mark.parametrize(
    ("roost_height", "from_plan"),
    [
        param(None, True, id="default-roost-follows-plan"),
        param(250.0, False, id="explicit-roost-stays-fixed")
    ]
)
def test_searched_preserves_roost_height_when_fitting_roost_slot(
    from_plan    : bool,
    monkeypatch  : MonkeyPatch,
    roost_height : float | None
):
    """
    Asserts that `searched` keeps the raised launch's height on the roost
    when fitting a roost field with `roost.height_m` unset, leaves an
    explicit `roost.height_m` unchanged, and scales the roost once.
    """
    settings = Settings(plan=short(), roost=Home(height_m=roost_height))
    cal      = Calibration(
        drones     = 2000,
        duration_s = 1.5,
        fields     = ("roost.free_share",),
        seeds      = 1,
        targets    = ("polarization",)
    )
    recorded: dict[str, object] = {}

    def fake_kept(**asked: object) -> tuple[None, SimpleNamespace]:
        """
        Records the roost height, band, and plan height passed to the
        flight, and marks velocities nonfinite if `free_share` is wrong.
        """
        composite = asked["composite"]
        plan      = asked["plan"]
        recorded["plan_height_m"]   = plan.height_m
        recorded["plan_similarity"] = plan.similarity
        recorded["roost_band_m"]    = composite.roost.band_m
        recorded["roost_height_m"]  = composite.roost.height_m
        frames = ones((asked["count"], 1, 3))
        return None, SimpleNamespace(
            positions  = frames,
            velocities = where(isclose(composite.roost.free_share, 0.4), frames, nan)
        )

    monkeypatch.setattr(module, "opened", lambda *_: None)
    monkeypatch.setattr(module, "kept", fake_kept)
    monkeypatch.setattr(
        module,
        "differential_evolution",
        lambda objective, **kwargs: OptimizeResult(fun=objective(array([[0.4]]))[0])
    )

    assert isfinite(cal.searched(settings).fun)
    assert recorded["plan_height_m"] > settings.plan.height_m
    expected = recorded["plan_height_m"] if from_plan else roost_height
    assert recorded["roost_height_m"] == expected
    assert_allclose(
        recorded["roost_band_m"],
        settings.roost.band_m * recorded["plan_similarity"]
    )


def test_verdict_rejects_when_fewer_than_three_finite_points_exist():
    """
    Asserts that `verdict` returns `nan` for the slope and rejects when too
    few finite speed correlation readings exist for a regression.
    """
    held = {
        30  : Dataset(
            {
                "extent_m"             : ("seed", array([200.0, nan])),
                "spacing_difference_m" : ("seed", array([1.5, nan])),
                "speed_correlation_m"  : ("seed", array([200.0 * 0.36, nan]))
            }
        ),
        100 : Dataset(
            {
                "extent_m"             : ("seed", array([500.0, nan])),
                "spacing_difference_m" : ("seed", array([1.4, nan])),
                "speed_correlation_m"  : ("seed", array([500.0 * 0.36, nan]))
            }
        )
    }

    checked = Calibration().verdict(held)

    assert checked["accepted"] is False
    assert checked["correlation_holds"] is False
    assert isnan(checked["slope"])


@mark.parametrize(
    ("changes", "diverged"),
    [
        param({}, "positions", id="positions-under-the-default-targets"),
        param({"targets": ("polarization",)}, "velocities", id="polarization-alone")
    ]
)
def test_searched_scores_a_non_finite_statistic_as_infinite(
    changes     : dict[str, tuple[str, ...]],
    diverged    : str,
    monkeypatch : MonkeyPatch
):
    """
    Asserts that the objective `searched` minimizes scores a candidate
    as `inf` where its values pass `Settings` validation and one drone's
    `diverged` values are `nan` in one frame of its flight, both beside a
    finite candidate, whose score stays the one it takes alone, and in a
    generation holding no finite candidate.
    """
    cal = Calibration(
        drones     = 10,
        duration_s = 1.5,
        fields     = ("noise.amplitude",),
        seeds      = 1,
        **changes
    )

    def fake_kept(**asked: object) -> tuple[None, SimpleNamespace]:
        """
        Marks one drone's reading as nonfinite in the penultimate frame when
        the candidate has zero noise.
        """
        frames = ones((asked["count"], cal.drones, 3))
        scale  = where(asked["composite"].noise.amplitude > 0, 1.0, nan)
        return None, SimpleNamespace(
            **{
                "positions"  : frames,
                "velocities" : frames,
                diverged     : frames.at[-2, 0].multiply(scale)
            }
        )

    def fake_search(
        objective : Callable[[ndarray], ndarray],
        **kwargs  : object
    ) -> OptimizeResult:
        """
        Returns the best score across three batches, including an invalid
        batch.
        """
        batches = [
            objective(array([amplitudes]))
            for amplitudes in ([1.0], [0.0, 1.0], [0.0, 0.0])
        ]
        return OptimizeResult(
            fun     = min(batch.min() for batch in batches),
            batches = batches
        )

    monkeypatch.setattr(module, "kept", fake_kept)
    monkeypatch.setattr(module, "differential_evolution", fake_search)

    alone, beside, none_finite = cal.searched(Settings(plan=short())).batches

    assert isfinite(alone[0])
    assert_allclose(beside, [inf, alone[0]])
    assert_allclose(none_finite, [inf, inf])


def test_verdict_rejects_when_only_one_size_has_finite_correlation_readings():
    """
    Asserts that three distinct extents at one flock size cannot establish a
    slope across sizes.
    """
    held = {
        size: Dataset(
            {
                "extent_m"             : ("seed", array(extents)),
                "spacing_difference_m" : ("seed", full(3, 1.3)),
                "speed_correlation_m"  : ("seed", array(extents) * ratio)
            }
        )
        for size, extents, ratio in (
            (30, [200.0, 210.0, 220.0], 0.36),
            (100, [500.0, 510.0, 520.0], nan)
        )
    }

    checked = Calibration().verdict(held)

    assert checked["spacing_difference_holds"] is True
    assert isnan(checked["slope"])
    assert checked["correlation_holds"] is False
    assert checked["accepted"] is False


def test_verdict_uses_the_t_interval_at_calibration_confidence():
    """
    Asserts that the noisy slope's 95% Student's t interval includes the
    starling norm and its 50% interval excludes it.
    """
    held = {
        size: Dataset(
            {
                "extent_m"             : ("seed", full(2, extent)),
                "spacing_difference_m" : ("seed", full(2, 1.3)),
                "speed_correlation_m"  : ("seed", array(ratios) * extent)
            }
        )
        for size, extent, ratios in (
            (30, 100.0, [0.34, 0.38]),
            (100, 300.0, [0.28, 0.32])
        )
    }

    wide   = Calibration(confidence=0.95).verdict(held)
    narrow = Calibration(confidence=0.50).verdict(held)
    margin = t.ppf(0.975, df=2) * sqrt(0.001)
    shift  = margin - t.ppf(0.75, df=2) * sqrt(0.001)

    assert_allclose(wide["slope"], 0.27)
    assert_allclose(wide["slope_error"], sqrt(0.001))
    assert_allclose(wide["slope_low"], 0.27 - margin)
    assert_allclose(wide["slope_high"], 0.27 + margin)
    assert narrow["slope"] == wide["slope"]
    assert narrow["slope_error"] == wide["slope_error"]
    assert_allclose(narrow["slope_low"] - wide["slope_low"], shift)
    assert_allclose(wide["slope_high"] - narrow["slope_high"], shift)
    assert wide["accepted"] is True
    assert narrow["accepted"] is False


@mark.slow
@mark.parametrize(
    ("seed", "seeds", "turn_deg"),
    [
        param(0, 1, 0.0, id="straight"),
        param(-1, 2, 90.0, id="turn")
    ]
)
def test_a_tiny_calibration_runs_end_to_end_under_vmap(
    seed     : int,
    seeds    : int,
    turn_deg : float
):
    """
    Asserts that the search objective agrees with the saved target means for
    a straight flight and for a prescribed turn over two launches starting
    from a negative seed.
    """
    cal = Calibration(
        drones         = 10,
        duration_s     = 2.0,
        fields         = ("coupling.coupling_per_s", "noise.amplitude"),
        generations    = 1,
        held_out_seeds = seeds,
        held_out_sizes = (10, 12),
        population     = 2,
        seeds          = seeds
    )

    plan = short(
        drones   = 10,
        seed     = seed,
        seeds    = 1,
        turn_deg = turn_deg
    )
    tree = cal.flown(Settings(plan=plan))

    assert set(tree["held_out"].children) == {"10", "12"}
    assert tree["held_out/10"].sizes["seed"] == seeds
    assert len(tree["fitted"].values) == 2
    assert tree.attrs["seed"] == seed
    assert isfinite(tree.attrs["objective"])
    departure = (
        (tree["target_mean"].values - tree["target_norm"].values)
        / tree["target_spread"].values
    )
    assert_allclose(
        tree.attrs["objective"], sqrt((departure**2).mean()), rtol=1e-4
    )
