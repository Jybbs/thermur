"""
Pins `Sweep`, meaning the flights it holds by size beside each size's
fixed-speed control, the run length its pilot flight sets, and the slope of
each statistic against the size.
"""

from common.drones import short, small
from dataclasses   import fields, replace
from equinox       import tree_at
from jax           import tree
from numpy         import array, array_equal, full, isnan, nan, ndarray, zeros
from numpy.testing import assert_allclose, assert_array_equal
from pathlib       import Path
from pytest        import MonkeyPatch, fixture, mark, param, raises
from types         import SimpleNamespace
from xarray        import DataTree, Dataset

from thermur.controller.schemas import Alarm, Composite, Escape
from thermur.environment.air    import Air
from thermur.metrics.flight     import Flight
from thermur.metrics.schemas    import Plan
from thermur.metrics.sweep      import CONTROL, Sweep
from thermur.pipeline.settings  import Settings


@mark.slow
def test_a_sweep_flies_each_size_beside_its_fixed_speed_control():
    """
    Asserts that a sweep of two sizes holds each size's statistics under the
    size, beside its control holding every drone at the cruise speed, each
    run no longer than the settling plus `longest_s`.
    """
    plan  = short()
    sweep = Sweep(
        longest_s = 1.0,
        pilot_s   = 2.0,
        seeds     = 2,
        sizes     = (9, 12)
    )

    tree = sweep.flown(Composite.from_settings(Settings(plan=plan)), plan)

    assert set(tree.children) == {"12", "9"}
    for size in sweep.sizes:
        node = tree[str(size)]
        assert node.attrs["drones"] == size
        assert plan.settled_s < node.attrs["duration_s"] <= plan.settled_s + 1.0
        assert node.sizes["seed"] == 2
        assert_allclose(node[CONTROL]["group_speed_m_s"], plan.cruise_m_s, rtol=1e-3)


@fixture
def empty_flight(monkeypatch: MonkeyPatch):
    """
    Returns equal exposure and radius on all paths so the timing cases
    exercise the snapshot bounds without flying the flock.
    """
    table = Dataset({"excess_k": ("seed", [0.0]), "end_radius_m": ("seed", [0.0])})
    monkeypatch.setattr(
        Flight,
        "flown",
        lambda air, model, plan: SimpleNamespace(
            alarmed           = array([0]),
            escape_statistics = lambda reference, window: table
        )
    )


@mark.usefixtures("empty_flight")
def test_a_fire_sweep_allows_float_rounding_at_the_threat_span():
    """
    Thirty-one snapshots spaced 4.1 seconds apart span `122.99999999999999`
    seconds in double precision, which still covers a 123-second plan, even
    where the final kept frame time rounds slightly above 123 seconds, while
    a plan genuinely exceeding 123 seconds is rejected.
    """
    settings = small()
    grid     = settings.threat.grid.model_copy(
        update = {"interval_s": 4.1, "snapshots": 31}
    )
    threat    = settings.threat.model_copy(update={"grid": grid, "speed_m_s": 0.5})
    base      = settings.model_copy(update={"threat": threat})
    sweep     = Sweep(approaches_m_s=(0.5,))
    composite = Composite.from_settings(base)
    for plan in (
        short(duration_s=123.0),
        short(duration_s=123.0, frame_every=3, step_s=0.1)
    ):
        assert_array_equal(
            sweep.approached(
                composite,
                base.model_copy(update={"plan": plan})
            ).speed_m_s,
            [0.5]
        )

    for plan in (
        short(duration_s=123.01),
        short(duration_s=123.0, frame_every=1, step_s=0.09)
    ):
        with raises(ValueError, match="outlasts the threat's snapshots"):
            sweep.approached(composite, base.model_copy(update={"plan": plan}))


@mark.usefixtures("empty_flight")
@mark.parametrize("window_s", [(0.0, 120.0), (4.0, 125.0)])
def test_a_fire_sweep_can_end_at_the_last_retained_snapshot(
    window_s: tuple[float, float]
):
    """
    Both windows keep 26 snapshots 4.8 seconds apart. The first interval
    rounds down, and in the later window the endpoints also round to just
    under 120 seconds apart. Neither window covers another hundredth.
    """
    settings = small()
    grid     = settings.threat.grid.model_copy(
        update = {"interval_s": 4.8, "snapshots": 27}
    )
    cropped = settings.model_copy(
        update = {
            "crop"   : settings.crop.model_copy(update={"window_s": window_s}),
            "plan"   : short(duration_s=120.0),
            "threat" : settings.threat.model_copy(
                update = {"grid": grid, "speed_m_s": 0.5}
            )
        }
    )
    sweep     = Sweep(approaches_m_s=(0.5,))
    composite = Composite.from_settings(cropped)

    assert_array_equal(sweep.approached(composite, cropped).speed_m_s, [0.5])
    with raises(ValueError, match="outlasts the cropped"):
        sweep.approached(
            composite,
            cropped.model_copy(update={"plan": short(duration_s=120.01)})
        )


def test_a_fire_sweep_checks_the_snapshots_left_after_cropping():
    """
    Asserts that keeping only the first half of a thirty-second field leaves
    a sixteen-second launch one second short of data. At fifteen seconds the
    front and its edge just reach the western median column at 60 m.
    """
    settings = small()
    grid     = settings.threat.grid.model_copy(update={"snapshots": 3})
    cropped  = settings.model_copy(
        update = {
            "crop"   : settings.crop.model_copy(
                update = {"window_s": (0.0, 15.0), "x_m": (0.0, 160.0)}
            ),
            "plan"   : short(duration_s=16.0),
            "threat" : settings.threat.model_copy(update={"grid": grid})
        }
    )

    with raises(ValueError, match="outlasts the cropped"):
        Sweep(approaches_m_s=(2 / 3,)).approached(
            Composite.from_settings(cropped),
            cropped
        )


@mark.parametrize(
    "plan",
    [
        param(
            short(duration_s=120.0, frame_every=1, step_s=0.11),
            id = "final-frame-past-span"
        ),
        param(
            short(duration_s=120.01, frame_every=10, step_s=0.1),
            id = "duration-past-span"
        )
    ]
)
def test_a_fire_sweep_checks_both_requested_duration_and_final_sampled_frame(
    plan: Plan
):
    """
    Asserts that the sweep rejects a plan when either its requested duration
    or its final kept frame time exceeds the uncropped or cropped snapshots.
    """
    settings  = small()
    uncropped = settings.model_copy(
        update = {
            "plan"   : plan,
            "threat" : settings.threat.model_copy(
                update = {
                    "grid"      : settings.threat.grid.model_copy(
                        update = {"interval_s": 15.0, "snapshots": 9}
                    ),
                    "speed_m_s" : 0.5
                }
            )
        }
    )
    cropped = settings.model_copy(
        update = {
            "crop"   : settings.crop.model_copy(update={"window_s": (0.0, 120.0)}),
            "plan"   : plan,
            "threat" : settings.threat.model_copy(
                update = {
                    "grid"      : settings.threat.grid.model_copy(
                        update = {"interval_s": 4.8, "snapshots": 27}
                    ),
                    "speed_m_s" : 0.5
                }
            )
        }
    )
    sweep = Sweep(approaches_m_s=(0.5,))

    with raises(ValueError, match="outlasts the threat's snapshots"):
        sweep.approached(Composite.from_settings(uncropped), uncropped)
    with raises(ValueError, match="outlasts the cropped snapshots"):
        sweep.approached(Composite.from_settings(cropped), cropped)


@mark.parametrize(
    ("speed", "east_m"),
    [
        param(5.0, 80.0, id="heated-columns"),
        param(1.0, 160.0, id="western-middle-column")
    ]
)
def test_a_fire_sweep_rejects_a_crop_that_heats_its_ambient_profile(
    east_m      : float,
    monkeypatch : MonkeyPatch,
    speed       : float
):
    """
    Asserts that the front and its edge must stay at or west of the first
    median column of the crop through its last snapshot, even where the full
    field keeps its median ahead of the front.
    """
    settings = small()
    crop     = settings.crop.model_copy(update={"x_m": (0.0, east_m)})
    cropped  = settings.model_copy(update={"crop": crop})

    def flown(air: Air, composite: Composite, plan: Plan) -> Flight:
        """
        Rejects any flight through a field with a heated reference.
        """
        raise AssertionError("The sweep flew before checking the cropped median")

    monkeypatch.setattr(Flight, "flown", flown)
    with raises(ValueError, match="median"):
        Sweep(approaches_m_s=(speed,)).approached(
            Composite.from_settings(cropped),
            cropped
        )


def test_a_fire_sweep_reads_the_three_paths_against_the_same_field_and_window(
    monkeypatch: MonkeyPatch
):
    """
    Asserts that each speed flies the same plan, removes the fire cues for
    the quiet flight and just the escape for the thermal control. Each score
    reads the fire field at its own positions over the same alarm frames,
    and the differences keep the sign of each seed.
    """
    settings  = small()
    composite = Composite.from_settings(settings)
    fields    = []
    windows   = []
    calls     = []

    def flown(air: Air, model: Composite, plan: Plan) -> SimpleNamespace:
        """
        Records the inputs and returns a different score for each arm.
        """
        assert plan is settings.plan
        if type(model.escape) is Escape:
            arm = 2
            assert air is fields[-1]
            assert model.thermal is composite.thermal
        elif (air.channels[air.names.index("excess")] == 0).all():
            arm = 1
            assert model is composite
        else:
            arm = 0
            assert model is composite
            fields.append(air)
            windows.append(array([len(fields)]))
        calls.append(arm)

        def scored(reference: Air, window: ndarray) -> Dataset:
            """
            Gives the turn less heat on the first seed and the same heat on
            the second. Only the faster front leaves the flock wider.
            """
            assert reference is fields[-1]
            assert window is windows[-1]
            return Dataset(
                {
                    "hottest_k"    : ("seed", [10 + arm, 10 - arm]),
                    "excess_k"     : ("seed", [1 + arm, 1]),
                    "end_radius_m" : ("seed", [10 - arm * (len(fields) - 1), 10 - arm])
                }
            )

        return SimpleNamespace(
            alarmed           = windows[-1] if arm == 0 else array([0]),
            escape_statistics = scored
        )

    monkeypatch.setattr(Flight, "flown", flown)

    table = Sweep(approaches_m_s=(1.0, 2.0)).approached(composite, settings)

    assert calls == [0, 1, 2, 0, 2]
    assert_allclose(table.speed_m_s, [1.0, 2.0])
    assert_allclose(table.hottest_k.sel(condition="fire_quiet"), [[-1, 1]] * 2)
    assert_allclose(table.hottest_k.sel(condition="fire_thermal"), [[-2, 2]] * 2)
    assert table.turn_favored.dims == ("speed_m_s", "seed")
    assert_array_equal(table.turn_favored, [[True, False], [False, False]])


def test_a_fire_sweep_refuses_settings_naming_a_simulation():
    """
    Asserts that settings naming a simulation's output end the sweep before
    any flight, since only the parametric threat takes an approach speed.
    """
    named = small().model_copy(update={"simulation": Path("wrf_sample.nc")})

    with raises(ValueError, match="takes a parametric threat"):
        Sweep(approaches_m_s=(1.0,)).approached(
            Composite.from_settings(named),
            named
        )


def test_a_fire_sweep_refuses_to_hold_the_last_snapshot_past_the_front():
    """
    Asserts that a launch lasting longer than the threat's grid cannot
    report an approach speed over the unobserved part.
    """
    longer = small().model_copy(update={"plan": short(duration_s=16.0)})

    with raises(ValueError, match="outlasts"):
        Sweep().approached(Composite.from_settings(longer), longer)


@mark.slow
def test_a_fire_flight_turns_down_the_alertness_plane_only_with_the_turn_on():
    """
    Asserts that under the default settings a flock flying beside a front
    gradient fires while flying, seed by seed, the same commands, forces,
    positions, spins, strains, and velocities as a flock holding no escape,
    which flies straight with no alarms, whereas with `turning` set it
    turns down the fitted alertness plane, turning faster under a shorter
    `firing_s`.
    """
    plan      = short(drones=100, duration_s=6.0)
    composite = Composite.from_settings(Settings(plan=plan))
    assert {field.name for field in fields(composite.escape)} == {
        "alarm_m", "firing_s", "reaction_s", "refractory_s", "relaxation_s", "turning"
    }

    air = Air.from_dataset(
        Dataset(
            {
                "excess"      : (
                    ("Time", "height", "south_north", "west_east"),
                    full((2, 2, 2, 2), 5.0)
                ),
                "front"       : ("south_north", [0.0, 40.0]),
                "temperature" : ("west_east", [318.15, 318.15]),
                "u"           : (
                    ("Time", "height", "south_north", "west_east"),
                    zeros((2, 2, 2, 2))
                ),
                "v"           : (
                    ("Time", "height", "south_north", "west_east"),
                    zeros((2, 2, 2, 2))
                ),
                "w"           : (
                    ("Time", "height", "south_north", "west_east"),
                    zeros((2, 2, 2, 2))
                )
            },
            coords = {
                "Time"        : [0.0, 100.0],
                "height"      : [0.0, 1000.0],
                "south_north" : [900.0, 1100.0],
                "west_east"   : [0.0, 4000.0]
            }
        )
    )
    turning = replace(composite, escape=replace(composite.escape, turning=True))
    faster  = replace(
        composite,
        escape = replace(
            composite.escape,
            firing_s = composite.escape.firing_s / 2,
            turning  = True
        )
    )

    default, without, turned, hastened = (
        Flight.flown(air, model, plan).frames
        for model in (composite, replace(composite, escape=Escape()), turning, faster)
    )

    assert (default.alarms[..., 0] == Alarm.FIRING).any()
    assert (default.strains > 0).any()
    assert (without.alarms == 0).all()
    tree.map(
        assert_array_equal,
        tree_at(lambda frames: frames.alarms, default, without.alarms),
        without
    )
    assert not array_equal(turned.velocities, without.velocities)
    assert abs(float(without.velocities[:, -1, :, 1].mean())) < 0.5
    assert float(turned.velocities[:, -1, :, 1].mean()) > (
        float(without.velocities[:, -1, :, 1].mean())
    )
    assert float(hastened.velocities[:, -1, :, 1].mean()) > (
        float(turned.velocities[:, -1, :, 1].mean())
    )


@mark.parametrize("height_m", [None, 150.0, 175.0])
def test_each_size_centers_the_band_for_its_pilot_flight_and_control(
    height_m    : float | None,
    monkeypatch : MonkeyPatch
):
    """
    Asserts that every flight uses the height its flock launches at,
    including a flock raised for clearance, unless the band is set.
    """
    heights = []

    def flown(air: object, composite: Composite, plan: Plan) -> SimpleNamespace:
        """
        Records the roost's height and returns a pilot of zero relaxation.
        """
        heights.append((plan.drones, composite.roost.height_m))
        return SimpleNamespace(
            autocorrelation_s = array([0.0]),
            rearrangement_s   = array([0.0]),
            still_statistics  = Dataset()
        )

    monkeypatch.setattr(Flight, "flown", flown)
    settings  = Settings(roost={"height_m": height_m})
    sweep     = Sweep(sizes=(100, 2000, 3000))
    composite = Composite.from_settings(settings)
    if height_m is None:
        sweep.flown(composite, settings.plan, follow_launch=True)
    else:
        sweep.flown(composite, settings.plan)

    assert heights == [
        (size, Plan(drones=size).height_m if height_m is None else height_m)
        for size in sweep.sizes
        for _ in range(3)
    ]


def test_a_pilot_reading_no_relaxation_still_flies_the_pilot_s_length(
    monkeypatch: MonkeyPatch
):
    """
    Asserts that a size whose pilot integrates both relaxation times to zero
    flies `pilot_s` past the settling rather than the settling alone.
    """
    plan = short()
    monkeypatch.setattr(
        Flight,
        "flown",
        lambda air, composite, run: SimpleNamespace(
            autocorrelation_s = array([0.0]),
            rearrangement_s   = array([0.0]),
            still_statistics  = Dataset()
        )
    )

    tree = Sweep(pilot_s=3.0, sizes=(9,)).flown(
        Composite.from_settings(Settings(plan=plan)),
        plan
    )

    assert tree["9"].attrs["duration_s"] == plan.settled_s + 3.0


def test_a_run_spans_its_share_of_the_slower_relaxation_time(monkeypatch: MonkeyPatch):
    """
    Asserts that a size whose pilot reads an autocorrelation time of 1 s
    and a rearrangement time of 5 s flies `spans` of the slower past the
    settling.
    """
    plan = short()
    monkeypatch.setattr(
        Flight,
        "flown",
        lambda air, composite, run: SimpleNamespace(
            autocorrelation_s = array([1.0]),
            rearrangement_s   = array([5.0]),
            still_statistics  = Dataset()
        )
    )

    tree = Sweep(pilot_s=3.0, sizes=(9,), spans=2.0).flown(
        Composite.from_settings(Settings(plan=plan)),
        plan
    )

    assert tree["9"].attrs["duration_s"] == plan.settled_s + 10.0


def test_a_statistic_growing_as_a_power_of_the_size_reads_that_power():
    """
    Asserts that a statistic growing as the square root of the size reads a
    slope of one half with no error, leaving out a seed it was not measured
    on, while a statistic negative on any seed reads no slope.
    """
    tree = DataTree.from_dict(
        {
            str(size): Dataset(
                {
                    "grown"  : ("seed", array([size**0.5, size**0.5, nan])),
                    "signed" : ("seed", array([1.0, -1.0, 1.0]))
                },
                attrs = {"drones": size}
            )
            for size in (10, 100, 1000)
        }
    )

    slopes = Sweep.slopes(tree)

    assert list(slopes.statistic.values) == ["grown"]
    assert_allclose(slopes.slope, [0.5])
    assert_allclose(slopes.error, [0.0], atol=1e-12)


def test_a_tree_reads_its_sizes_in_ascending_order_by_flight():
    """
    Asserts that `sized` reads a tree holding its sizes largest first in
    ascending order, each the composite's statistics by default and the
    control's under `CONTROL`.
    """
    tree = DataTree.from_dict(
        {
            path: Dataset({"read": ("seed", array([value]))}, attrs={"drones": size})
            for size in (100, 10)
            for path, value in ((str(size), size), (f"{size}/{CONTROL}", -size))
        }
    )

    assert {size: table.read.item() for size, table in Sweep.sized(tree).items()} == {
        10  : 10.0,
        100 : 100.0
    }
    assert list(Sweep.sized(tree, CONTROL)) == [10, 100]
    assert Sweep.sized(tree, CONTROL)[10].read.item() == -10.0


@mark.parametrize(
    ("autocorrelation_s", "rearrangement_s", "past_settling_s"),
    [
        param([nan, 4.0], [nan, nan], 8.0, id="no-rearrangement"),
        param([nan, nan], [nan, 4.0], 8.0, id="no-autocorrelation"),
        param([nan, nan], [nan, nan], 3.0, id="neither")
    ]
)
def test_undefined_pilot_times_do_not_set_the_run_length(
    autocorrelation_s : list[float],
    monkeypatch       : MonkeyPatch,
    past_settling_s   : float,
    rearrangement_s   : list[float]
):
    """
    Asserts that a relaxation time no seed of the pilot measures stays
    undefined, and leaves the run length to the time measured, or to
    `pilot_s` where neither is.
    """
    plan  = short()
    times = {
        "autocorrelation_s" : array(autocorrelation_s),
        "rearrangement_s"   : array(rearrangement_s)
    }
    monkeypatch.setattr(
        Flight,
        "flown",
        lambda air, composite, run: SimpleNamespace(
            **times,
            still_statistics = Dataset()
        )
    )
    tree = Sweep(pilot_s=3.0, sizes=(8,), spans=2.0).flown(
        Composite.from_settings(Settings(plan=plan)),
        plan
    )
    assert tree["8"].attrs["duration_s"] == plan.settled_s + past_settling_s
    assert [isnan(tree["8"].attrs[name]) for name in times] == [
        isnan(read).all() for read in times.values()
    ]
