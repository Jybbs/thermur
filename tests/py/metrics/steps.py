"""
Pins the flight's steps, meaning the reference flight the settings describe,
its frames and statistics as tables, one trial step per open slot, and the
sweep through still air.
"""

from common.declarations import PACKAGED
from common.drones       import short, small, still_air
from numpy               import full, nextafter
from numpy.testing       import assert_allclose, assert_array_equal
from pytest              import MonkeyPatch, mark, param, raises
from types               import SimpleNamespace
from unittest.mock       import create_autospec
from xarray              import DataTree, Dataset

from thermur.controller.schemas import Composite
from thermur.environment.air    import Air
from thermur.metrics            import steps
from thermur.metrics.flight     import Flight
from thermur.metrics.schemas    import Plan
from thermur.metrics.sweep      import Sweep
from thermur.metrics.trials     import Trial
from thermur.pipeline.graph     import Graph
from thermur.pipeline.settings  import Settings
from thermur.repo.checkout      import Checkout

pytestmark = mark.reads(*PACKAGED)


def test_a_trial_step_flies_its_trial_against_the_settings_composite(
    monkeypatch: MonkeyPatch
):
    """
    Asserts that a trial step passes `Trial.flown` the air, the composite
    it reads, and the plan the settings hold, returning the table the trial
    returns.
    """
    trial = Trial(
        candidates = {},
        conditions = {},
        measures   = (),
        slot       = "cohesion"
    )
    settings  = Settings(plan=short())
    air       = still_air()
    composite = Composite.from_settings(settings)
    table     = Dataset()
    monkeypatch.setattr(
        Trial,
        "flown",
        replaced := create_autospec(Trial.flown, return_value=table)
    )

    flown = steps.flown_trial(
        air,
        composite,
        "digest",
        settings,
        trial
    )

    assert flown is table
    replaced.assert_called_once_with(
        trial,
        air,
        composite,
        settings.plan,
        follow_launch = True
    )


@mark.parametrize("height_m", [None, 150.0, 175.0])
def test_a_trial_step_holds_each_launch_height_unless_the_band_is_set(
    height_m    : float | None,
    monkeypatch : MonkeyPatch
):
    """
    Asserts that each condition and the replay use their own launch heights
    unless the settings fix the band for every flight.
    """
    settings = Settings(plan=short(drones=2000), roost={"height_m": height_m})
    trial    = Trial(
        candidates = {},
        conditions = {"low": {"drones": 30}, "raised": {"drones": 3000}},
        measures   = (),
        slot       = "cohesion"
    )
    flown = create_autospec(Flight.flown)
    flown.return_value.statistics              = Dataset()
    flown.return_value.likelihoods.side_effect = LookupError
    monkeypatch.setattr(Flight, "flown", flown)

    with raises(LookupError):
        steps.flown_trial(
            still_air(),
            Composite.from_settings(settings),
            "digest",
            settings,
            trial
        )

    assert [
        (run.drones, item.roost.height_m)
        for _, item, run in (call.args for call in flown.call_args_list)
    ] == [
        (size, short(drones=size).height_m if height_m is None else height_m)
        for size in (30, 3000, trial.drones)
    ]
    models = flown.return_value.likelihoods.call_args.args[1]
    assert models["reference"].roost.height_m == (
        short(drones=trial.drones).height_m if height_m is None else height_m
    )


def test_each_open_slot_is_tried_by_a_step_of_its_own(clone: Checkout):
    """
    Asserts that the graph declares one trial step for each listed trial.
    """
    nodes = Graph(checkout=clone).driver.graph.nodes

    assert {trial.name for trial in Trial.listed()} <= set(nodes)
    assert "launch_comparison" in nodes


@mark.parametrize(("seed", "seeds"), [(0, 8), (1, 4)])
def test_a_launch_comparison_needs_eight_further_seeds(seed: int, seeds: int):
    """
    Asserts that neither the selection seeds nor a smaller batch can produce
    a verdict.
    """
    settings = Settings(plan=Plan(seed=seed, seeds=seeds))
    with raises(ValueError, match="eight seeds"):
        steps.launch_comparison(
            still_air(),
            Composite.from_settings(settings),
            "digest",
            settings
        )


@mark.parametrize("height_m", [None, 150.0, 175.0])
def test_a_launch_comparison_holds_each_launch_height_unless_the_band_is_set(
    height_m    : float | None,
    monkeypatch : MonkeyPatch
):
    """
    Asserts that both launches fly each condition with the band at that
    condition's launch height unless the settings fix the band for every
    flight, at a spacing whose launch height changes with the flock's size.
    """
    settings = Settings(
        plan  = Plan(seed=1, seeds=8, spacing_m=60.0),
        roost = {"height_m": height_m}
    )
    flown = create_autospec(Flight.flown)
    flown.return_value.statistics = Dataset(
        {
            measure.statistic: ("seed", full(settings.plan.seeds, 1.0))
            for trial in Trial.listed() for measure in trial.measures
        }
    )
    monkeypatch.setattr(Flight, "flown", flown)

    steps.launch_comparison(
        still_air(),
        Composite.from_settings(settings),
        "digest",
        settings
    )

    heights = [
        (run.height_m, item.roost.height_m)
        for _, item, run in (call.args for call in flown.call_args_list)
    ]
    assert len({launch_m for launch_m, _ in heights}) > 1
    assert [band_m for _, band_m in heights] == [
        launch_m if height_m is None else height_m for launch_m, _ in heights
    ]


@mark.parametrize(
    ("only", "reach", "under"),
    [
        param(None, nextafter(0.01, 0.0), True, id="every-reach-just-below"),
        param(None, 0.01, False, id="every-reach-at-one-percent"),
        param((20.0, False), 0.5, False, id="gaussian-small-turn"),
        param((20.0, True), 0.5, False, id="uniform-small-turn"),
        param((90.0, False), 0.5, False, id="gaussian-large-turn"),
        param((90.0, True), 0.5, False, id="uniform-large-turn")
    ]
)
def test_a_turn_reach_passes_only_below_one_percent_on_every_turn_and_launch(
    monkeypatch : MonkeyPatch,
    only        : tuple[float, bool] | None,
    reach       : float,
    under       : bool
):
    """
    Asserts that `under_one_percent` holds only where the mean reach stays
    below 1% on both turns under both launches, from the last value below 1%
    to one launch reaching half of one turn beside three far below it.
    """
    settings = Settings(plan=Plan(seed=1, seeds=8))

    def measured(air: Air, composite: Composite, plan: Plan) -> SimpleNamespace:
        """
        Supplies `reach` on the turn and launch `only` names, or on every
        flight where it names none, and a tenth of a percent elsewhere.
        """
        values = {
            measure.statistic: 1.0
            for trial in Trial.listed() for measure in trial.measures
        }
        values["turn_reach"] = 0.001
        if only in (None, (plan.turn_deg, plan.uniform)):
            values["turn_reach"] = reach
        return SimpleNamespace(
            statistics = Dataset(
                {name: (
                    "seed",
                    full(plan.seeds, value)
                ) for name, value in values.items()}
            )
        )

    monkeypatch.setattr(Flight, "flown", measured)

    assert bool(
        steps.launch_comparison(
            still_air(),
            Composite.from_settings(settings),
            "digest",
            settings
        ).under_one_percent
    ) == under


@mark.parametrize(("loss", "gain"), [(False, True), (True, True), (False, False)])
def test_the_launch_verdict_combines_the_slots_and_reports_reach_separately(
    gain        : bool,
    loss        : bool,
    monkeypatch : MonkeyPatch
):
    """
    Asserts that only a gain without a loss passes across all slots,
    regardless of a shorter turn reach, and each launch flies every distinct
    condition once with the same seeds.
    """
    settings = Settings(plan=Plan(seed=1, seeds=8))
    trials   = Trial.listed()
    flown    = set()

    def measured(air: Air, composite: Composite, plan: Plan) -> SimpleNamespace:
        """
        Supplies a gain in border density and a loss in the spread of
        turning radii independently, with shorter reach under uniform draws.
        """
        assert plan not in flown
        flown.add(plan)
        assert (plan.seed, plan.seeds) == (1, 8)
        assert composite.roost.height_m == plan.height_m
        values = {
            measure.statistic: 1.0 for trial in trials for measure in trial.measures
        }
        values["border_density"]  += float(gain and plan.uniform)
        values["equal_radius_cv"] += float(loss and plan.uniform)
        values["turn_reach"]       = plan.turn_deg / (20000 if plan.uniform else 10000)
        return SimpleNamespace(
            statistics = Dataset(
                {name: (
                    "seed",
                    full(plan.seeds, value)
                ) for name, value in values.items()}
            )
        )

    monkeypatch.setattr(Flight, "flown", measured)
    result = steps.launch_comparison(
        still_air(),
        Composite.from_settings(settings),
        "digest",
        settings
    )

    assert bool(result.favored.sel(candidate="uniform")) == (gain and not loss)
    assert not result.favored.sel(candidate="reference")
    assert result.under_one_percent
    assert set(result.turn_deg.values) == {20, 90}
    assert_allclose(result.turn_reach.sel(candidate="uniform"), result.turn_deg / 20000)
    assert_allclose(
        result.turn_reach.sel(candidate="reference"),
        result.turn_deg / 10000
    )
    assert set(result.measure.values) == {
        f"{trial.slot}.{measure.statistic}.{measure.condition or 'spread'}"
        for trial in trials for measure in trial.measures
        if measure.statistic != "turn_reach"
    }
    assert {plan.changed(uniform=not plan.uniform) for plan in flown} == flown


def test_the_graph_flies_the_plan_the_settings_hold(clone: Checkout):
    """
    Asserts that the `flight` step flies the plan the settings hold under
    their composite, and that `frames` and `statistics` lay that flight out.
    """
    settings = small()

    computed = Graph(checkout=clone, settings=settings).compute(
        "flight",
        "frames",
        "statistics"
    )

    assert isinstance(computed["flight"], Flight)
    assert computed["flight"].plan == settings.plan
    assert_array_equal(
        computed["frames"].positions,
        computed["flight"].frames.positions
    )
    assert computed["statistics"].identical(computed["flight"].statistics)


@mark.parametrize("height_m", [None, 150.0, 175.0])
def test_the_sweep_step_flies_the_settings_composite_and_plan(
    height_m    : float | None,
    monkeypatch : MonkeyPatch
):
    """
    Asserts that the `sweep` step flies the default sweep under the
    composite and the plan the settings hold, returning its tree.
    """
    settings  = Settings(plan=short(), roost={"height_m": height_m})
    composite = Composite.from_settings(settings)
    tree      = DataTree()
    monkeypatch.setattr(
        Sweep,
        "flown",
        replaced := create_autospec(Sweep.flown, return_value=tree)
    )

    assert steps.sweep(composite, "digest", settings) is tree
    replaced.assert_called_once_with(
        Sweep(),
        composite,
        settings.plan,
        follow_launch = height_m is None
    )
