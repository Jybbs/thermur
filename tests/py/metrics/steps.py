"""
Pins the flight's steps, meaning the reference flight the settings describe,
its frames and statistics as tables, one trial step per open slot, flown
only on a fire a setting may be chosen on, the sweep through still air, and
the flights through the held-out fires beside their spread.
"""

from common.declarations import PACKAGED
from common.drones       import short, small, still_air
from numpy.testing       import assert_array_equal
from pytest              import MonkeyPatch, mark, raises
from unittest.mock       import create_autospec
from xarray              import DataTree, Dataset, open_dataset
from xarray.testing      import assert_identical

from thermur.controller.schemas  import Composite
from thermur.environment.schemas import Fires, Grid, ParametricThreat
from thermur.environment.wrf     import WrfOutput
from thermur.metrics             import steps
from thermur.metrics.flight      import Flight
from thermur.metrics.held_out    import HeldOut
from thermur.metrics.sweep       import Sweep
from thermur.metrics.trials      import Trial
from thermur.pipeline.graph      import Graph
from thermur.pipeline.settings   import Settings
from thermur.repo.checkout       import Checkout

pytestmark = mark.reads(*PACKAGED)


def test_a_trial_is_refused_on_a_held_out_fire(clone: Checkout):
    """
    Asserts that a trial step, which ranks the candidates a setting is
    chosen from, raises under settings naming a held-out window the clone
    holds, flying nothing.
    """
    settings = small()
    path     = clone.root / Fires().held_out[0].window.path
    path.parent.mkdir(exist_ok=True, parents=True)
    settings.threat.dataset.to_netcdf(path, engine="netcdf4")
    graph = Graph(
        checkout = clone,
        settings = settings.model_copy(update={"simulation": path})
    )

    with raises(ValueError, match="is held out, so no setting is chosen on it"):
        graph.compute(Trial.listed()[0].name)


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


def test_each_trial_reads_the_fire_a_setting_may_be_chosen_on(clone: Checkout):
    """
    Asserts that every trial step reads the `chosen_fire` step, which
    refuses a held-out window, and that the steps flying the held-out fires
    do not.
    """
    nodes = Graph(checkout=clone).driver.graph.nodes

    assert {
        trial.name
        for trial in Trial.listed()
        if {"air", "chosen_fire"} & set(nodes[trial.name].input_types)
        != {"chosen_fire"}
    } == set()
    assert "chosen_fire" not in nodes["held_out_statistics"].input_types


def test_the_graph_flies_each_held_out_fire_and_saves_its_spread(
    clone       : Checkout,
    monkeypatch : MonkeyPatch
):
    """
    Asserts that a recorded run flies the settings' composite and plan
    through every held-out window the clone holds, each centered at its
    front's head mid-flight, here 100 m east and 40 m north, and saves the
    statistics by fire beside their spread, the spread adding no statistic.
    """
    settings = small()
    output   = WrfOutput.from_threat(
        ParametricThreat(
            edge_m = 10.0,
            grid   = Grid(
                columns    = 16,
                interval_s = 1.0,
                levels     = 10,
                rows       = 2,
                snapshots  = 3
            ),
            speed_m_s = 100.0
        ),
        crop = settings.crop
    )
    monkeypatch.setattr(
        WrfOutput,
        "from_fetched",
        create_autospec(WrfOutput.from_fetched, return_value=output)
    )
    monkeypatch.setattr(Flight, "flown", flown := create_autospec(Flight.flown))
    monkeypatch.setattr(HeldOut, "scored", lambda self, air, flight: flight.statistics)
    flown.return_value.statistics = Dataset({"polarization": ("seed", [0.25, 0.75])})
    graph = Graph(checkout=clone, recorded=True, settings=settings)

    computed = graph.compute("held_out_spread", "held_out_statistics")

    assert computed["held_out_statistics"].fire.values.tolist() == list(Fires().windows)
    assert [
        (held.roost.center_m, plan)
        for _, held, plan in (call.args for call in flown.call_args_list)
    ] == [
        ((100.0, 40.0), settings.plan.changed(center_m=(100.0, 40.0, 60.0)))
    ] * (2 * len(Fires().windows))
    assert set(computed["held_out_spread"].data_vars) == {"polarization"}
    assert computed["held_out_spread"].attrs == {
        "drones"     : settings.plan.drones,
        "duration_s" : settings.plan.duration_s,
        "fires"      : list(Fires().windows),
        "seed"       : settings.plan.seed,
        "seeds"      : settings.plan.seeds
    }
    assert_identical(
        computed["held_out_spread"],
        HeldOut.spread(computed["held_out_statistics"])
    )
    folder = graph.recorder.run_directory
    assert sorted(path.name for path in folder.glob("*.nc")) == [
        "held_out_spread.nc", "held_out_statistics.nc"
    ]
    with open_dataset(folder / "held_out_spread.nc", engine="netcdf4") as saved:
        assert_identical(saved, computed["held_out_spread"])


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


def test_the_held_out_steps_fly_the_settings_composite_and_plan(
    monkeypatch: MonkeyPatch
):
    """
    Asserts that the `held_out_statistics` step passes `HeldOut.flown` the
    composite, the outputs, and the plan the settings hold under the default
    arrival, returning its table, and that the `held_out_spread` step
    returns the spread of the table it reads.
    """
    settings  = Settings(plan=short())
    composite = Composite.from_settings(settings)
    outputs   = {"wrfout_W3F7R4": WrfOutput.from_settings(small())}
    table     = Dataset(
        {"polarization": (("fire", "seed"), [[1.0, 3.0], [5.0, 9.0]])},
        coords = {"fire": ["first", "second"]}
    )
    monkeypatch.setattr(
        HeldOut,
        "flown",
        replaced := create_autospec(HeldOut.flown, return_value=table)
    )

    assert steps.held_out_statistics(composite, outputs, "digest", settings) is table
    replaced.assert_called_once_with(HeldOut(), composite, outputs, settings.plan)
    assert_identical(steps.held_out_spread(table, "digest"), HeldOut.spread(table))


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
