"""
Pins `HeldOut`, meaning that each held-out fire is flown with the roost's
disk and the launch centered at the head its front has partway into the
flight, that the flights share one set of seeds and are laid out by fire,
and that the spread sets each statistic's standard deviation across the
fires beside its standard error across the seeds, adding no statistic.
"""

from common.drones  import flock_of, short
from dataclasses    import fields
from numpy          import append, arange, broadcast_to, nan, sqrt, where
from numpy.testing  import assert_allclose, assert_array_equal
from pydantic       import ValidationError
from pytest         import MonkeyPatch, fixture, mark, param, raises
from unittest.mock  import Mock, create_autospec
from xarray         import Dataset, full_like
from xarray.testing import assert_equal

from thermur.controller.schemas  import Composite
from thermur.environment.air     import Air
from thermur.environment.schemas import Crop, Grid, ParametricThreat
from thermur.environment.wrf     import WrfOutput
from thermur.metrics.flight      import Flight
from thermur.metrics.held_out    import HeldOut
from thermur.metrics.schemas     import Plan
from thermur.pipeline.settings   import Settings


@fixture
def composite(plan: Plan) -> Composite:
    """
    Builds the composite the default settings describe under `plan`.
    """
    return Composite.from_settings(Settings(plan=plan))


@fixture
def plan() -> Plan:
    """
    Builds the plan of a flight of 60 s launched at 160 m east, 40 m north,
    and 60 m up.
    """
    return short(center_m=(160.0, 40.0, 60.0), duration_s=60.0)


def advancing(speed_m_s: float, **grid: object) -> WrfOutput:
    """
    Wraps a threat whose front advances `speed_m_s` on a grid of 20 columns,
    3 rows, and 12 levels over 3 snapshots 15 s apart unless `grid` says
    otherwise, cropped to the fixed heights from 20 m to 100 m.
    """
    return WrfOutput.from_threat(
        ParametricThreat(
            edge_m = 10.0,
            grid   = Grid(
                **{
                    "columns"   : 20,
                    "levels"    : 12,
                    "rows"      : 3,
                    "snapshots" : 3
                } | grid
            ),
            speed_m_s = speed_m_s
        ),
        crop = Crop(floor_m=20.0, levels=5, spacing_m=20.0)
    )


@mark.parametrize(
    ("arrival", "head"),
    [
        param(0.25, (140.0, 60.0), id="a-quarter-in"),
        param(0.5, (300.0, 60.0), id="mid-flight")
    ]
)
def test_a_fire_is_centered_at_the_head_its_front_has_at_the_arrival(
    arrival   : float,
    composite : Composite,
    head      : tuple[float, float],
    plan      : Plan
):
    """
    Asserts that the roost's disk and the launch move to the head a front
    advancing 10 m each second has 15 s and 30 s into a flight of 60 s, the
    launch keeping its height and every other slot and field as it was.
    """
    held, flight = HeldOut(arrival=arrival).centered(composite, advancing(10.0), plan)

    assert flight.center_m == (*head, 60.0)
    assert {
        slot.name
        for slot in fields(composite)
        if getattr(held, slot.name) is not getattr(composite, slot.name)
    } == {"roost"}
    assert vars(held.roost) == vars(composite.roost) | {"center_m": head}
    assert flight.model_dump(exclude={"center_m"}) == plan.model_dump(
        exclude = {"center_m"}
    )


@mark.parametrize("duration_s", [50.0, 90.0])
def test_a_missing_midpoint_snapshot_is_refused(
    composite  : Composite,
    duration_s : float,
    plan       : Plan
):
    """
    Asserts that a snapshot before the midpoint cannot stand in for one
    missing between two snapshots or after the last.
    """
    with raises(ValueError, match="No snapshot records the front"):
        HeldOut().centered(
            composite,
            advancing(10.0),
            plan.changed(duration_s=duration_s)
        )


@mark.parametrize("arrival", [0.0, 1.0])
def test_an_arrival_at_either_end_of_the_flight_is_refused(arrival: float):
    """
    Asserts that the front's arrival falls strictly inside the flight, so a
    share of zero or of one is refused.
    """
    with raises(ValidationError, match="arrival"):
        HeldOut(arrival=arrival)


def test_each_fire_is_flown_at_its_own_head_and_laid_out_by_its_name(
    composite   : Composite,
    monkeypatch : MonkeyPatch,
    plan        : Plan
):
    """
    Asserts that each output is flown through its own air under the
    composite and the plan centered at its own front's head mid-flight,
    300 m east for a front advancing 10 m each second and 140 m for one
    advancing 5 m, and that the flights' statistics are laid out along
    `fire` under the names the outputs are held by.
    """
    outputs = {"fast": advancing(10.0), "slow": advancing(5.0)}
    monkeypatch.setattr(HeldOut, "scored", lambda self, air, flight: flight.statistics)
    monkeypatch.setattr(
        Flight,
        "flown",
        flown := create_autospec(
            Flight.flown,
            side_effect = [
                Mock(statistics=Dataset({"polarization": ("seed", [0.5, 0.75])})),
                Mock(statistics=Dataset({"polarization": ("seed", [0.25, 0.5])})),
                Mock(statistics=Dataset({"polarization": ("seed", [0.25, 1.0])})),
                Mock(statistics=Dataset({"polarization": ("seed", [0.5, 0.75])}))
            ]
        )
    )

    table = HeldOut().flown(composite, outputs, plan)
    assert_equal(
        table.sel(condition="fire", drop=True),
        Dataset(
            {"polarization": (("fire", "seed"), [[0.5, 0.75], [0.25, 1.0]])},
            coords = {"fire": ["fast", "slow"]}
        )
    )
    assert_allclose(
        table.polarization.sel(condition="fire_quiet"),
        [[0.25, 0.25], [-0.25, 0.25]]
    )
    assert [
        (held.roost.center_m, flight.center_m)
        for _, held, flight in (call.args for call in flown.call_args_list)
    ] == [
        ((300.0, 60.0), (300.0, 60.0, 60.0)),
        ((300.0, 60.0), (300.0, 60.0, 60.0)),
        ((140.0, 60.0), (140.0, 60.0, 60.0)),
        ((140.0, 60.0), (140.0, 60.0, 60.0))
    ]
    assert_array_equal(
        [call.args[0].channels for call in flown.call_args_list],
        [sky.channels for output in outputs.values() for sky in (
            output.air, output.quiet
        )]
    )


def test_one_fire_under_two_names_flies_the_same_flight_twice():
    """
    Asserts that two fires holding the same air are flown over the same
    seeds, each giving the statistics a flight centered at that head gives
    alone, so the statistics move across the fires by nothing and the table
    keeps each statistic the flight lays out beside the paired scores, the
    quiet path scored in the plume it never read.
    """
    plan      = short(center_m=(160.0, 40.0, 60.0))
    composite = Composite.from_settings(Settings(plan=plan))
    output    = advancing(
        columns    = 16,
        interval_s = 1.0,
        levels     = 10,
        rows       = 2,
        speed_m_s  = 100.0
    )

    table    = HeldOut().flown(composite, {"first": output, "second": output}, plan)
    centered = HeldOut().centered(composite, output, plan)
    alone    = Flight.flown(output.air, *centered).statistics
    quiet    = HeldOut().scored(output.air, Flight.flown(output.quiet, *centered))

    assert output.head(1.0) == (100.0, 40.0)
    assert table.fire.values.tolist() == ["first", "second"]
    assert table.sizes["seed"] == plan.seeds
    assert set(table.data_vars) == set(alone.data_vars) | {
        "above_share", "closest_m", "dose_k_s", "dose_max_k_s", "dose_median_k_s",
        "dose_p90_k_s", "end_polarization", "end_radius_m", "excess_k",
        "hot_max_s", "hot_median_s", "hot_p90_s", "hot_s",
        "hot_share", "hottest_k", "rising_share", "splits"
    }
    assert table.condition.values.tolist() == ["fire", "quiet", "fire_quiet"]
    for fire in ("first", "second"):
        assert_equal(
            table.sel(condition="fire", drop=True, fire=fire)[list(alone)],
            alone
        )
        assert_equal(
            table.sel(condition="quiet", drop=True, fire=fire)[list(quiet)],
            quiet
        )
    assert_equal(
        table.sel(drop=True, fire="first"),
        table.sel(drop=True, fire="second")
    )
    assert_allclose(
        HeldOut.spread(table).polarization.sel(figure="deviation"),
        0.0,
        atol = 1e-12
    )


def test_the_closest_approach_is_the_least_distance_to_the_front():
    """
    Asserts that each seed's closest approach is the least distance to the
    burning ground any drone reads, and that a seed never inside the grid
    has none.
    """
    plan   = short()
    output = advancing(10.0)
    grid   = output.aloft
    near   = full_like(grid.temperature, 50.0).where(grid.west_east != 20.0, 30.0)
    air    = Air.from_dataset(grid.assign(excess=output.excess, front=near))
    spots  = broadcast_to(
        [20.0, 60.0, 60.0],
        (plan.seeds, plan.frames, plan.drones, 3)
    ).copy()
    spots[0, :, ::2, 0] = 60.0
    spots[1, ..., 2]    = 101.0
    flight              = Flight(
        composite = Composite.from_settings(Settings(plan=plan)),
        frames    = flock_of(spots, broadcast_to([1.0, 0.0, 0.0], spots.shape)),
        plan      = plan
    )

    assert_allclose(HeldOut().scored(air, flight).closest_m, [30.0, nan])


def test_the_end_polarization_reads_the_last_thirty_seconds():
    """
    Asserts that a flock whose headings cancel over the first half of the
    last 30 s and align over every other frame ends at half polarization.
    """
    plan       = short(duration_s=60.0)
    shape      = (plan.seeds, plan.frames, plan.drones, 3)
    cancelling = (plan.times > 30) & (plan.times <= 45)
    velocities = broadcast_to([1.0, 0.0, 0.0], shape).copy()
    velocities[:, cancelling, ::2] *= -1
    flight = Flight(
        composite = Composite.from_settings(Settings(plan=plan)),
        frames    = flock_of(broadcast_to([20.0, 60.0, 60.0], shape), velocities),
        plan      = plan
    )

    assert_allclose(
        HeldOut().scored(advancing(10.0).air, flight).end_polarization,
        0.5
    )


def test_the_scores_count_only_the_air_inside_the_grid():
    """
    Places half the drones above the band, a quarter in hot rising air,
    and the rest at both limits, then checks the dose and exposure of each
    group. The second seed flies entirely above the band and splits in half
    in the last frame.
    """
    plan      = short()
    composite = Composite.from_settings(Settings(plan=plan))
    output    = advancing(10.0)
    grid      = output.aloft
    hot       = grid.west_east == 20.0
    air       = Air.from_dataset(
        grid.assign(
            excess      = full_like(grid.temperature, 2.0).where(hot, 0.0),
            front       = output.front,
            temperature = full_like(grid.temperature, 325.15).where(hot, 323.15),
            w           = full_like(grid.w, 4.0).where(hot, composite.plant.descent_m_s)
        )
    )
    places = [[20.0, 60.0, 60.0], [60.0, 60.0, 60.0], [20.0, 60.0, 101.0]]
    spots  = broadcast_to(
        [[places[:2] * 3 + places[2:] * 6], [places[2:] * 12]],
        (plan.seeds, plan.frames, plan.drones, 3)
    ).copy()
    spots[1, -1, :6, 0] += 1000.0
    flight               = Flight(
        composite = composite,
        frames    = flock_of(spots, broadcast_to([1.0, 0.0, 0.0], spots.shape)),
        plan      = plan
    )
    scores = HeldOut().scored(air, flight)

    assert_allclose(scores.above_share, [0.5, 1.0])
    assert_allclose(scores.excess_k, [1.0, nan])
    assert_allclose(scores.hottest_k, [325.15, nan])
    assert_allclose(scores.hot_share, [0.5, nan])
    assert_allclose(scores.rising_share, [0.5, nan])
    assert_allclose(scores.dose_median_k_s, [2.0, nan])
    assert_allclose(scores.dose_p90_k_s, [4.0, nan])
    assert_allclose(scores.dose_max_k_s, [4.0, nan])
    assert_allclose(scores.dose_k_s[0], [4.0, 0.0] * 3 + [nan] * 6)
    assert_allclose(scores.hot_s[0], [2.0, 0.0] * 3 + [nan] * 6)
    assert_allclose(scores.end_polarization, 1.0)
    assert_allclose(scores.splits, [0, 1])
    assert_allclose(scores.giant_fraction[1], 0.5)
    assert_allclose(scores.end_radius_m[1], 500.0)


def test_the_seconds_above_the_limit_are_summarized_across_each_seeds_drones():
    """
    Asserts that each seed's median, 90th percentile, and maximum of the
    seconds above 50 °C and of the dose are taken across the drones inside
    the grid, 11 of them held in hot air for 0 to 10 frames beside one above
    the band, and that a seed flown entirely above the band has none.
    """
    plan   = short()
    output = advancing(10.0)
    grid   = output.aloft
    hot    = grid.west_east == 20.0
    air    = Air.from_dataset(
        grid.assign(
            excess      = full_like(grid.temperature, 2.0).where(hot, 0.0),
            front       = output.front,
            temperature = full_like(grid.temperature, 325.15).where(hot, 323.15)
        )
    )
    spots = broadcast_to(
        [60.0, 60.0, 60.0],
        (plan.seeds, plan.frames, plan.drones, 3)
    ).copy()
    spots[0, :, :11, 0] = where(arange(plan.frames)[:, None] < arange(11), 20.0, 60.0)
    spots[0, :, 11, 2]  = 101.0
    spots[1, ..., 2]    = 101.0
    flight              = Flight(
        composite = Composite.from_settings(Settings(plan=plan)),
        frames    = flock_of(spots, broadcast_to([1.0, 0.0, 0.0], spots.shape)),
        plan      = plan
    )
    scores = HeldOut().scored(air, flight)

    assert_allclose(scores.hot_s[0], append(plan.frame_s * arange(11), nan))
    assert_allclose(scores.hot_median_s, [5 * plan.frame_s, nan])
    assert_allclose(scores.hot_p90_s, [9 * plan.frame_s, nan])
    assert_allclose(scores.hot_max_s, [10 * plan.frame_s, nan])
    assert_allclose(scores.dose_median_k_s, [10 * plan.frame_s, nan])
    assert_allclose(scores.dose_p90_k_s, [18 * plan.frame_s, nan])
    assert_allclose(scores.dose_max_k_s, [20 * plan.frame_s, nan])


@mark.parametrize(
    ("values", "figures"),
    [
        param(
            [[1.0, 3.0], [5.0, nan]],
            {"deviation": sqrt(8.0), "error": nan, "mean": 3.0},
            id = "one-common-seed"
        ),
        param(
            [[1.0, nan], [nan, 5.0]],
            {"deviation": nan, "error": nan, "mean": nan},
            id = "no-common-seed"
        ),
        param(
            [[1.0, 3.0], [5.0, 9.0]],
            {"deviation": sqrt(12.5), "error": 1.5, "mean": 4.5},
            id = "two-fires-over-two-seeds"
        ),
        param(
            [[1.0, 3.0, nan], [5.0, 9.0, nan]],
            {"deviation": sqrt(12.5), "error": 1.5, "mean": 4.5},
            id = "a-seed-giving-no-value-is-left-out"
        ),
        param(
            [[2.0, 2.0, 2.0], [8.0, 8.0, nan]],
            {"deviation": sqrt(18.0), "error": 0.0, "mean": 5.0},
            id = "a-seed-one-fire-gives-no-value-is-left-out-of-every-fire"
        ),
        param(
            [[2.0, 2.0, 8.0], [2.0, 2.0, 8.0]],
            {"deviation": 0.0, "error": 2.0, "mean": 4.0},
            id = "fires-alike-move-only-across-seeds"
        ),
        param(
            [[1.0, 1.0, 1.0], [7.0, 7.0, 7.0]],
            {"deviation": sqrt(18.0), "error": 0.0, "mean": 4.0},
            id = "seeds-alike-move-only-across-fires"
        )
    ]
)
def test_the_spread_sets_the_deviation_across_fires_beside_the_error_across_seeds(
    figures : dict[str, float],
    values  : list[list[float]]
):
    """
    Asserts that a statistic's mean is taken over every fire and seed, its
    deviation as the sample standard deviation of the fires' means, and
    its error as the sample standard deviation of the seeds' means over the
    fires divided by the square root of the count of seeds giving a value,
    each over the seeds every fire gives a value at, and that the spread
    holds the statistics the table holds and no other.
    """
    table = Dataset(
        {
            "polarization" : (("fire", "seed"), values),
            "speed_m_s"    : (("fire", "seed", "rank"), [[[1.0]] * len(values[0])] * 2)
        },
        coords = {"fire": ["first", "second"]}
    )

    spread = HeldOut.spread(table)

    assert set(spread.data_vars) == set(table.data_vars)
    assert spread.speed_m_s.dims == ("figure", "rank")
    assert_allclose(
        spread.polarization.sel(figure=list(figures)),
        list(figures.values()),
        atol = 1e-12
    )
