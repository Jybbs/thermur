"""
Pins the flight's steps, meaning the reference flight the settings describe,
its frames and statistics as tables, one trial step per open slot, the sweep
through still air, and the calibration beside its reduced fit.
"""

from collections.abc     import Callable
from common.declarations import PACKAGED
from common.drones       import short, small, still_air
from numpy.testing       import assert_array_equal
from pytest              import MonkeyPatch, mark, param, raises
from unittest.mock       import create_autospec
from xarray              import DataTree, Dataset

from thermur.controller.schemas  import Composite
from thermur.metrics             import steps
from thermur.metrics.calibration import Calibration
from thermur.metrics.flight      import Flight
from thermur.metrics.sweep       import Sweep
from thermur.metrics.trials      import Trial
from thermur.pipeline.graph      import Graph
from thermur.pipeline.settings   import Settings
from thermur.repo.checkout       import Checkout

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


@mark.parametrize(
    ("step", "calibrated"),
    [
        param(steps.calibration, Calibration(), id="calibration"),
        param(steps.reduced_calibration, Calibration.reduced(), id="reduced")
    ]
)
def test_the_calibration_steps_fly_the_default_and_reduced_calibrations(
    calibrated  : Calibration,
    monkeypatch : MonkeyPatch,
    step        : Callable[[str, Settings], DataTree]
):
    """
    Asserts that the `calibration` and `reduced_calibration` steps fly the
    default and reduced calibrations under the settings they read, returning
    each one's tree.
    """
    settings = Settings(plan=short())
    tree     = DataTree()
    monkeypatch.setattr(
        Calibration,
        "flown",
        lambda cal, read: tree if (cal, read) == (calibrated, settings) else None
    )

    assert step("digest", settings) is tree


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
