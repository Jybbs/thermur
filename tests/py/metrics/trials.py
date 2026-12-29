"""
Pins `Measure`, `Trial`, and `summarized`, meaning how a measurement scores
a candidate, which candidates a trial keeps, the composites it flies, the
table a flown trial returns, and the mean and standard error across seeds.
"""

from common.drones import short, still_air
from dataclasses   import asdict, fields
from json          import loads
from math          import inf, isfinite, nan, sqrt
from numpy         import array, isnan
from numpy.testing import assert_allclose
from pytest        import Config, MonkeyPatch, fixture, mark, param, raises
from types         import SimpleNamespace
from xarray        import DataArray, Dataset, concat

from thermur.controller.components import Constant, Cruise, Elastic, InertialSpin, Projection, Weighted
from thermur.controller.schemas    import Composite
from thermur.docs.measured         import MEASURED
from thermur.environment.air       import Air
from thermur.metrics.flight        import Flight
from thermur.metrics.norms         import Norms
from thermur.metrics.schemas       import Plan
from thermur.metrics.trials        import Measure, REFERENCE, SIZES, Trial, summarized
from thermur.pipeline.settings     import Settings

TABLE = Dataset(
    {
        "spacing_m": (
            ("candidate", "condition", "seed"),
            array([[[4.0, 6.0], [1.0, 1.0]], [[2.0, 2.0], [0.0, 4.0]]])
        )
    },
    coords = {"candidate": [REFERENCE, "other"], "condition": ["dense", "sparse"]}
)


@mark.parametrize(
    ("measure", "expected"),
    [
        param(
            Measure(condition="dense", goal=inf, statistic="spacing_m"),
            [[4.0, 6.0], [2.0, 2.0]],
            id = "larger"
        ),
        param(
            Measure(condition="dense", goal=-inf, statistic="spacing_m"),
            [[-4.0, -6.0], [-2.0, -2.0]],
            id = "smaller"
        ),
        param(
            Measure(condition="sparse", goal=2.0, statistic="spacing_m"),
            [[-1.0, -1.0], [-2.0, -2.0]],
            id = "nearest"
        ),
        param(
            Measure(
                condition = "sparse",
                goal      = 2.0,
                level     = 9.0,
                statistic = "spacing_m"
            ),
            [[-1.0, -1.0], [-2.0, -2.0]],
            id = "level-unread-by-a-condition"
        ),
        param(
            Measure(statistic="spacing_m"),
            [[-1.5, -2.5], [-1.0, -1.0]],
            id = "flattest"
        ),
        param(
            Measure(level=2.0, statistic="spacing_m"),
            [[-sqrt(2.5), -sqrt(8.5)], [-sqrt(2.0), -sqrt(2.0)]],
            id = "flattest-about-level"
        )
    ]
)
def test_a_measure_scores_each_candidate_and_seed_so_larger_is_favored(
    expected : list[list[float]],
    measure  : Measure
):
    """
    Asserts that a measure reads its condition, or the spread across every
    condition about its mean or its level, and scores it so a larger score
    is favored, toward infinity, away from it, or nearest its goal.
    """
    assert_allclose(measure.score(TABLE), expected)


@fixture(scope="module")
def saved(pytestconfig: Config) -> dict[str, dict[str, object]]:
    """
    Reads the record of every trial the site's charts and the rules page's
    figures rest on.
    """
    return loads((pytestconfig.rootpath / MEASURED).read_text(encoding="utf-8"))


@mark.parametrize(
    "level",
    [param(None, id="about-its-mean"), param(0.96, id="about-a-level")]
)
def test_a_spread_across_conditions_has_no_reading_where_a_condition_has_none(
    level: float | None
):
    """
    Asserts that a seed holding 0.96 under one condition and no reading
    under the other scores no flatness, about its own mean or about a level,
    while a seed holding 0.96 under both scores a spread of zero.
    """
    table = Dataset(
        {
            "polarization": (
                ("candidate", "condition", "seed"),
                array([[[0.96, 0.96], [nan, 0.96]]])
            )
        },
        coords = {"candidate": ["other"], "condition": ["dense", "sparse"]}
    )

    assert_allclose(
        Measure(level=level, statistic="polarization").score(table),
        [[nan, 0.0]]
    )


def measure_of(slot: str, statistic: str) -> Measure:
    """
    Reads the measure of `statistic` the listed trial of `slot` holds.
    """
    (measure,) = (
        each
        for held in Trial.listed() if held.slot == slot
        for each in held.measures if each.statistic == statistic
    )
    return measure


def ranked(
    likelihoods: dict[str, dict[str, object]]
) -> dict[str, list[tuple[str, bool]]]:
    """
    Pairs, for each replayed flight recorded in `likelihoods`, every model
    recorded on it, in the order recorded, with whether its likelihood is a
    finite number.
    """
    return {
        flight: [
            (model, type(likelihood) in (float, int) and isfinite(likelihood))
            for model, likelihood in models.items()
        ]
        for flight, models in likelihoods.items()
    }


def table_of(
    held     : Trial,
    readings : dict[str, dict[str, dict[str, list[object]]]]
) -> Dataset:
    """
    Lays the `readings` recorded for `held`, by statistic, candidate, and
    condition, out as the table its measures score, with `nan` wherever a
    seed, or a whole condition, recorded no reading.
    """
    return Dataset(
        {
            name: DataArray(
                values,
                coords = {
                    "candidate" : list(rules),
                    "condition" : list(next(iter(rules.values())))
                },
                dims = ("candidate", "condition", "seed", "rank")[:values.ndim]
            )
            for name, rules in readings.items()
            for values in [
                array([list(rule.values()) for rule in rules.values()], dtype=float)
            ]
        }
    ).reindex(condition=list(held.conditions))


def test_a_changed_polarization_norm_reaches_every_measure_of_polarization(
    monkeypatch: MonkeyPatch
):
    """
    Asserts that every polarization measure of every listed trial is favored
    nearest the figure `Norms` declares once that figure changes.
    """
    norms = Norms.shipped()
    moved = norms["polarization"].model_copy(update={"figure": 0.5})
    monkeypatch.setattr(
        Norms,
        "shipped",
        lambda: Norms(norms.root | {"polarization": moved})
    )

    assert {
        (trial.slot, measure.goal if measure.level is None else measure.level)
        for trial in Trial.listed()
        for measure in trial.measures
        if measure.statistic == "polarization"
    } == {(slot, 0.5) for slot in ("coupling", "heading", "noise", "speed")}


@mark.parametrize(
    ("measures", "favored"),
    [
        param(
            (Measure(condition="dense", goal=-inf, statistic="spacing_m"),),
            True,
            id = "better"
        ),
        param(
            (Measure(condition="dense", goal=inf, statistic="spacing_m"),),
            False,
            id = "worse"
        ),
        param(
            (
                Measure(condition="dense", goal=-inf, statistic="spacing_m"),
                Measure(condition="sparse", goal=1.0, statistic="spacing_m")
            ),
            False,
            id = "better-and-worse"
        ),
        param(
            (Measure(condition="sparse", goal=inf, statistic="spacing_m"),),
            False,
            id = "within-error"
        )
    ]
)
def test_a_candidate_is_kept_only_where_no_measure_leaves_it_worse(
    favored  : bool,
    measures : tuple[Measure, ...]
):
    """
    Asserts that a candidate is kept where one measure leaves it better than
    the reference beyond the standard error and none leaves it worse, and
    that neither the reference nor a control scoring as the candidate does
    is ever kept.
    """
    kept = trial(*measures).favored(
        concat(
            [
                TABLE,
                (
                    TABLE.sel(candidate=["other"])
                         .assign_coords(candidate=["uncoupled"])
                )
            ],
            "candidate"
        )
    )

    assert kept.sel(candidate="other") == favored
    assert not kept.sel(candidate=REFERENCE)
    assert not kept.sel(candidate="uncoupled")


@mark.parametrize(
    ("gain", "favored", "seeds"),
    [
        param(1.1, True, [3.0, -1.0, -1.0, -1.0], id="past-the-sample-error"),
        param(1.0, False, [3.0, -1.0, -1.0, -1.0], id="at-the-sample-error"),
        param(0.9, False, [3.0, -1.0, -1.0, -1.0], id="within-the-sample-error"),
        param(9.0, False, [0.0, nan, nan, nan], id="one-seed")
    ]
)
def test_a_candidate_is_kept_only_past_the_sample_error(
    favored : bool,
    gain    : float,
    seeds   : list[float]
):
    """
    Asserts that a gain over a reference with no spread keeps a candidate
    past a standard error of 1, that one of 0.9 falls inside it though past
    the 0.87 dividing by the count of seeds gives, and that a gain resting
    on one seed keeps none.
    """
    table = Dataset(
        {
            "spacing_m": (
                ("candidate", "condition", "seed"),
                array([[[0.0] * 4] * 2, [[gain + seed for seed in seeds]] * 2])
            )
        },
        coords = {"candidate": [REFERENCE, "other"], "condition": ["dense", "sparse"]}
    )
    kept = trial(
        Measure(condition="dense", goal=inf, statistic="spacing_m")
    ).favored(table)

    assert kept.sel(candidate="other") == favored


@mark.parametrize("precision", ["float32", "float64"])
@mark.parametrize(
    ("dense", "favored", "level", "sparse"),
    [
        param([0.0, 0.0, 1.4, 0.0], False, 0.0, 0.0, id="ahead-by-the-error"),
        param(
            [1e6, 1e6, 1e6 + 1.4, 1e6],
            False,
            1e6,
            0.0,
            id = "ahead-by-the-error-at-a-million"
        ),
        param(
            [1e6, 1e6, 1e6 + 0.1, 1e6],
            False,
            1e6,
            0.0,
            id = "ahead-by-a-tenth-at-a-million"
        ),
        param(
            [0.0, 0.0, 7.9089, nan],
            False,
            0.0,
            0.0,
            id = "ahead-by-the-error-over-three-seeds"
        ),
        param(
            [1e-6, 1e-6, 1.400001, 1e-6],
            True,
            0.0,
            0.0,
            id = "ahead-a-millionth-past-the-error"
        ),
        param(
            [2**-32, 2**-32, 4 + 2**-32, 2**-32],
            True,
            0.0,
            0.0,
            id = "ahead-a-part-in-two-to-the-32-past-the-error"
        ),
        param([0.0, 0.0, -1.4, 0.0], True, 0.0, 9.0, id="behind-by-the-error"),
        param(
            [1e6, 1e6, 1e6 - 1.4, 1e6],
            True,
            1e6,
            9.0,
            id = "behind-by-the-error-at-a-million"
        ),
        param(
            [-1e-6, -1e-6, -1.400001, -1e-6],
            False,
            0.0,
            9.0,
            id = "behind-a-millionth-past-the-error"
        ),
        param(
            [-2**-32, -2**-32, -4 - 2**-32, -2**-32],
            False,
            0.0,
            9.0,
            id = "behind-a-part-in-two-to-the-32-past-the-error"
        )
    ]
)
def test_a_gain_equal_to_the_sample_error_neither_wins_nor_falls_behind(
    dense     : list[float],
    favored   : bool,
    level     : float,
    precision : str,
    sparse    : float
):
    """
    Asserts that seeds holding one step above the reference's `level` and
    the rest at it, whose mean gain equals its standard error over four
    seeds or three, win nothing on that score, at zero or at a million, and
    that the same gain behind leaves the candidate no worse, so a win on the
    other score keeps it. Moving the three seeds a millionth, or two to the
    power of -32, off the level puts the gain that far past the error and
    reverses each, with the readings at single and at double precision.
    """
    table = Dataset(
        {
            "spacing_m": (
                ("candidate", "condition", "seed"),
                array(
                    [[[level] * 4, [0.0] * 4], [dense, [sparse] * 4]],
                    dtype = precision
                )
            )
        },
        coords = {"candidate": [REFERENCE, "other"], "condition": ["dense", "sparse"]}
    )
    kept = trial(
        Measure(condition="dense", goal=inf, statistic="spacing_m"),
        Measure(condition="sparse", goal=inf, statistic="spacing_m")
    ).favored(table)

    assert kept.sel(candidate="other") == favored


@mark.parametrize(
    ("conditions", "favored", "readings"),
    [
        param(["dense"], False, [nan, inf], id="none"),
        param(["dense"], False, [1.0, inf], id="one"),
        param(["dense"], True, [1.0, 1.0], id="two"),
        param(["dense", "sparse"], True, [nan, inf], id="none-beside-a-win"),
        param(["dense", "sparse"], True, [1.0, inf], id="one-beside-a-win")
    ]
)
def test_a_candidate_needs_a_sample_error_to_beat_a_missing_reference(
    conditions : list[str],
    favored    : bool,
    readings   : list[float]
):
    """
    Asserts that a score missing for the reference favors a candidate only
    where at least two finite readings support its mean, and that fewer
    readings leave it no worse, so a win on another score keeps it.
    """
    table = Dataset(
        {
            "spacing_m": (
                ("candidate", "condition", "seed"),
                array([[[nan, nan], [0.0, 0.0]], [readings, [9.0, 9.0]]])
            )
        },
        coords = {"candidate": [REFERENCE, "other"], "condition": ["dense", "sparse"]}
    )
    kept = trial(
        *(
            Measure(condition=condition, goal=inf, statistic="spacing_m")
            for condition in conditions
        )
    ).favored(table)

    assert kept.sel(candidate="other") == favored


@mark.parametrize(
    ("favored", "reference", "candidate"),
    [
        param(True, [0.0, 0.0], [0.0, 0.0], id="two-on-both-sides"),
        param(False, [0.0, 0.0], [1.0, inf], id="one-for-the-candidate"),
        param(False, [0.0, 0.0], [nan, inf], id="none-for-the-candidate"),
        param(False, [1.0, inf], [1.0, 1.0], id="one-for-the-reference")
    ]
)
def test_a_candidate_fails_where_a_score_cannot_show_it_is_no_worse(
    candidate : list[float],
    favored   : bool,
    reference : list[float]
):
    """
    Asserts that a candidate with a clear win on one score is kept only
    where both sides of the other score have at least two finite readings.
    """
    table = Dataset(
        {
            "spacing_m": (
                ("candidate", "condition", "seed"),
                array([[reference, [0.0, 0.0]], [candidate, [9.0, 9.0]]])
            )
        },
        coords = {"candidate": [REFERENCE, "other"], "condition": ["dense", "sparse"]}
    )
    kept = trial(
        Measure(condition="dense", goal=inf, statistic="spacing_m"),
        Measure(condition="sparse", goal=inf, statistic="spacing_m")
    ).favored(table)

    assert kept.sel(candidate="other") == favored


@mark.parametrize(
    ("conditions", "drones"),
    [
        param({"spontaneous": {}}, 9, id="trial-size"),
        param({"small": {"drones": 10}}, 10, id="condition-size")
    ]
)
def test_a_trial_flies_its_own_flock_size_unless_its_condition_sets_one(
    conditions  : dict[str, dict[str, int | float]],
    drones      : int,
    monkeypatch : MonkeyPatch
):
    """
    Asserts that a trial flies the flock size it holds rather than the
    plan's, and the size a condition sets over both, while its short replay
    flies the trial's own size.
    """
    sizes: list[int] = []

    def flown(air: Air, composite: Composite, plan: Plan) -> SimpleNamespace:
        """
        Records the flock size of the plan, returning no statistics for a
        long flight and stopping the trial at the short replay.
        """
        sizes.append(plan.drones)
        if plan.seeds == 1:
            raise LookupError
        return SimpleNamespace(statistics=Dataset())

    monkeypatch.setattr(Flight, "flown", flown)
    with raises(LookupError):
        Trial(
            candidates = {},
            conditions = conditions,
            drones     = 9,
            measures   = (),
            slot       = "heading"
        ).flown(still_air(), Composite.from_settings(Settings()), short())

    assert sizes == [drones, 9]


def test_a_flown_trial_tables_every_flight_beside_its_ranks():
    """
    Asserts that flying a trial returns its statistics by candidate,
    condition, and seed, whether each candidate is favored, and the rank
    of each model on each candidate's replayed flight, a replay as short as
    the flights.
    """
    flown = Trial(
        candidates = {"elastic": Elastic()},
        conditions = {"small": {"drones": 10}},
        drones     = 10,
        duration_s = 2.0,
        measures   = (Measure(statistic="spacing_m"),),
        replay_s   = 2.0,
        slot       = "cohesion"
    ).flown(still_air(), Composite.from_settings(Settings()), short())

    assert dict(flown.sizes)["candidate"] == 2
    assert flown.spacing_m.dims == ("candidate", "condition", "seed")
    assert list(flown.model.values) == [REFERENCE, "elastic"]
    assert flown.log_likelihood.dims == ("candidate", "model")
    assert not flown.favored.sel(candidate=REFERENCE)


def test_a_single_integer_reading_has_no_standard_error():
    """
    Asserts that a single count supplies a mean without a sample deviation.
    """
    summary = summarized(DataArray([3], dims="seed"))

    assert summary["mean"] == 3
    assert isnan(summary["error"])


def test_a_standard_error_takes_the_deviation_with_one_degree_of_freedom_removed():
    """
    Asserts that seeds of 5, 1, 1, and 1, whose squared departures from
    their mean of 2 sum to 12, deviate by the root of 12 over 3, which is 2,
    for a standard error of 2 over the root of 4, which is 1.
    """
    summary = summarized(DataArray([5.0, 1.0, 1.0, 1.0], dims="seed"))

    assert summary["mean"] == 2.0
    assert summary["error"] == 1.0


def test_a_summary_reads_the_mean_across_seeds_beside_its_standard_error():
    """
    Asserts that the summary keeps every dimension but the seed, the mean of
    each pair of seeds beside half the distance between them.
    """
    summary = summarized(TABLE["spacing_m"])

    assert summary["mean"].values.tolist() == [[5.0, 1.0], [2.0, 2.0]]
    assert summary["error"].values.tolist() == [
        [1.0, 0.0],
        [0.0, 2.0]
    ]


def test_a_summary_uses_only_the_finite_seeds_for_its_mean_and_error():
    """
    Asserts that the same two seeds contribute to the mean, the sample
    deviation, and the count in the standard error.
    """
    summary = summarized(DataArray([1.0, inf, 3.0, nan], dims="seed"))

    assert summary["mean"] == 2.0
    assert summary["error"] == 1.0


def test_a_trial_flies_the_reference_then_each_candidate_then_each_control():
    """
    Asserts that a trial lays out the reference first, each candidate in the
    slot next, and each control with its slots changed last.
    """
    settings   = Settings()
    composite  = Composite.from_settings(settings)
    composites = trial().composites(composite, settings.plan.similarity)

    assert list(composites) == [REFERENCE, "other", "uncoupled"]
    assert composites[REFERENCE] is composite
    assert composites["other"].coupling == Weighted().scaled(settings.plan.similarity)
    assert composites["uncoupled"].coupling == Constant(coupling_per_s=0.0)
    assert composites["other"].cohesion == composite.cohesion


def test_a_trial_scales_each_candidate_and_control_as_the_reference_is_scaled():
    """
    Asserts that a trial flies each candidate and each control scaled from
    a starling flock by the plan's similarity, as `Composite.from_settings`
    scales the reference.
    """
    settings   = Settings()
    similarity = settings.plan.similarity
    composites = Trial(
        candidates = {"inertial": InertialSpin()},
        conditions = {"dense": {}},
        controls   = {"fixed": {"speed": Cruise(fixed=True)}},
        measures   = (),
        slot       = "heading"
    ).composites(Composite.from_settings(settings), similarity)

    assert composites["inertial"].heading == InertialSpin().scaled(similarity)
    assert composites["fixed"].speed == Cruise(fixed=True).scaled(similarity)


def test_a_trials_record_carries_each_candidates_own_fields():
    """
    Asserts that what a trial flies under holds the fields of each
    candidate's own class, so a changed candidate default changes it.
    """
    (heading,) = (held for held in Trial.listed() if held.slot == "heading")

    assert heading.described(Settings())["trial"]["candidates"] == {
        name: asdict(held) for name, held in heading.candidates.items()
    }


@mark.parametrize("held", Trial.listed(), ids=lambda held: held.slot)
def test_each_recorded_replay_ranks_every_composite_on_every_flight(
    held  : Trial,
    saved : dict[str, dict[str, object]]
):
    """
    Asserts that every listed trial records a finite likelihood of each
    composite it flies on the replayed flight of each, the reference first,
    then each candidate, then each control.
    """
    composites = [REFERENCE, *held.candidates, *held.controls]

    assert ranked(saved["log_likelihood"][held.slot]) == dict.fromkeys(
        composites,
        [(name, True) for name in composites]
    )


@mark.parametrize("model", ["other", "unexpected"])
@mark.parametrize(
    "likelihood",
    [
        param(None, id="absent"),
        param(nan, id="nan"),
        param(-inf, id="infinite"),
        param("-1.5", id="text"),
        param(True, id="flag")
    ]
)
def test_a_replay_keeps_every_model_and_marks_one_without_a_finite_likelihood(
    likelihood : object,
    model      : str
):
    """
    Asserts that a recorded flight keeps every model recorded on it, a
    composite the trial flies or one it does not, and marks one whose
    likelihood is absent, not a number, infinite, or no number at all, so
    the record of such a flight fails the check of every composite ranked
    on it.
    """
    models = {"other": -1.5, REFERENCE: -1.5} | {model: likelihood}

    assert ranked({"other": models}) == {
        "other": [(name, name != model) for name in models]
    }


def test_each_listed_trial_opens_a_slot_of_the_composite_once():
    """
    Asserts that each trial names a slot the composite declares, no slot
    twice, and each step's name from its slot.
    """
    trials = Trial.listed()
    slots  = [trial.slot for trial in trials]

    assert len(set(slots)) == len(slots)
    assert set(slots) <= {field.name for field in fields(Composite)}
    assert [trial.name for trial in trials] == [f"{slot}_trial" for slot in slots]


@mark.parametrize("held", Trial.listed(), ids=lambda held: held.slot)
def test_each_recorded_verdict_follows_from_the_recorded_readings(
    held  : Trial,
    saved : dict[str, dict[str, object]]
):
    """
    Asserts that the measures each listed trial declares keep, out of the
    readings recorded for it, the candidates its record names, so a changed
    measure, or a changed norm a measure reads, fails until the trial is
    flown again.
    """
    table = table_of(held, saved["readings"][held.slot])

    assert table.candidate.values[held.favored(table).values].tolist() == (
        saved["favored"][held.slot]
    )


def test_each_recorded_trial_flew_under_the_declared_defaults(
    saved: dict[str, dict[str, object]]
):
    """
    Asserts that every listed trial records what it flew under, meaning the
    settings and the candidates as they are declared, so a changed default
    fails until the trial is flown again.
    """
    trials = {trial.slot: trial for trial in Trial.listed()}

    assert saved["flown_under"] == {
        slot: trial.described(Settings()) for slot, trial in trials.items()
    }


def test_every_listed_condition_setting_no_size_flies_the_middle_size():
    """
    Asserts that each flight whose condition sets no flock size flies the
    middle of `SIZES`, whatever the plan's own flock size.
    """
    plan = Settings().plan

    assert {
        plan.changed(drones=trial.drones).changed(**changes).drones
        for trial in Trial.listed()
        for changes in trial.conditions.values()
        if "drones" not in changes
    } == {SIZES["middle"]["drones"]}


def test_every_listed_trial_flies_the_sizes_its_tables_were_measured_at():
    """
    Asserts that every flight of every listed trial flies one of the sizes
    `SIZES` holds, whatever the plan's own flock size.
    """
    plan = Settings().plan

    assert {
        plan.changed(drones=trial.drones).changed(**changes).drones
        for trial in Trial.listed()
        for changes in trial.conditions.values()
    } <= {size["drones"] for size in SIZES.values()}


def test_every_listed_trial_replays_each_composite_for_ten_seconds():
    """
    Asserts that every trial the package runs flies each composite for 10 s
    for the models to rank.
    """
    assert {trial.replay_s for trial in Trial.listed()} == {10.0}


def test_the_cohesion_trial_lists_projection_and_scores_opacity_and_giant_fraction():
    """
    Asserts that the cohesion trial includes `Projection` among
    its candidates and scores both `giant_fraction` nearest one and
    `sky_visibility` nearest marginal opacity.
    """
    (cohesion,) = (held for held in Trial.listed() if held.slot == "cohesion")

    assert isinstance(cohesion.candidates["projection"], Projection)
    assert measure_of("cohesion", "giant_fraction").goal == 1.0
    assert 0.20 <= measure_of("cohesion", "sky_visibility").goal <= 0.42


def test_the_coupling_trial_favors_a_flat_polarization_only_near_a_starling_flock():
    """
    Asserts that the coupling trial scores a flock holding a disordered
    polarization of 0.15 at every spacing, and one holding 0.999, below
    one holding a polarization near the figure `Norms` declares that
    changes modestly across the spacings, and that one holding that figure
    everywhere scores zero.
    """
    norm  = Norms.shipped()["polarization"].figure
    table = Dataset(
        {
            "polarization": (
                ("candidate", "condition", "seed"),
                array(
                    [
                        [[0.15], [0.15], [0.15]],
                        [[norm + 0.02], [norm], [norm - 0.03]],
                        [[0.999], [0.999], [0.999]],
                        [[norm], [norm], [norm]]
                    ]
                )
            )
        },
        coords = {
            "candidate" : ["disordered", "ordered", "saturated", "starling"],
            "condition" : ["dense", "middle", "sparse"]
        }
    )
    disordered, ordered, saturated, starling = (
        measure_of("coupling", "polarization")
        .score(table)
        .values.ravel()
    )

    assert disordered < ordered
    assert saturated < ordered < starling == 0


def test_the_heading_trial_favors_a_spontaneous_spectral_peak_nearest_zero():
    """
    Asserts that the heading trial scores a spontaneous correlation peaking
    at zero frequency, the overdamped form measured on starling flocks,
    above one peaking at a traveling wave's 0.45 Hz.
    """
    measure = measure_of("heading", "spectral_peak_hz")
    table   = Dataset(
        {
            "spectral_peak_hz": (
                ("candidate", "condition", "seed"),
                array([[[0.0, 0.0]], [[0.45, 0.45]]])
            )
        },
        coords = {"candidate": ["relaxing", "waving"], "condition": ["spontaneous"]}
    )

    assert measure.score(table).values.tolist() == [[0.0, 0.0], [-0.45, -0.45]]


def test_the_heading_trial_favors_equal_radius_turning_nearest_zero():
    """
    Asserts that the heading trial scores a low equal-radius CV above
    a higher one, and favors a candidate reading a finite CV where the
    reference fails to turn the flock and reads `nan`.
    """
    measure = measure_of("heading", "equal_radius_cv")
    table   = Dataset(
        {
            "equal_radius_cv": (
                ("candidate", "condition", "seed"),
                array([[[0.20, 0.22]], [[0.55, 0.58]]])
            )
        },
        coords = {"candidate": ["soliton", "rigid"], "condition": ["large"]}
    )
    assert_allclose(measure.score(table).values, [[-0.20, -0.22], [-0.55, -0.58]])

    nan_table = Dataset(
        {
            "spacing_m": (
                ("candidate", "condition", "seed"),
                array([[[nan, nan], [1.0, 1.0]], [[0.20, 0.22], [1.0, 1.0]]])
            )
        },
        coords = {"candidate": [REFERENCE, "other"], "condition": ["dense", "sparse"]}
    )
    kept = trial(
        Measure(condition="dense", goal=0.0, statistic="spacing_m")
    ).favored(nan_table)
    assert bool(kept.sel(candidate="other"))


def trial(*measures: Measure) -> Trial:
    """
    Builds a trial of one coupling candidate and one control, chosen by
    `measures`.
    """
    return Trial(
        candidates = {"other": Weighted()},
        conditions = {"dense": {}, "sparse": {}},
        controls   = {"uncoupled": {"coupling": Constant(coupling_per_s=0.0)}},
        measures   = measures,
        slot       = "coupling"
    )
