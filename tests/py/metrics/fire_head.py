"""
Pins `FireHead`, meaning that the launch and the roost move to the fire
head, that a flock held in air of known values scores the heat, the dose,
the warm seconds, the rising air, and the time outside the data those values
give, and that the sample's air and the air with no fire are flown over the
same seeds, both paths scored in the fire's air.
"""

from common.declarations import PACKAGED
from common.drones       import flock_of, short, small
from dataclasses         import replace
from equinox             import tree_at
from math                import nan
from numpy               import (
    arange,
    asarray,
    broadcast_to,
    float32,
    full,
    nextafter,
    ones
)
from numpy.testing import assert_allclose
from pytest        import MonkeyPatch, fixture, mark, param, raises
from xarray        import Dataset

from thermur.controller.schemas  import Composite
from thermur.environment.air     import Air
from thermur.environment.schemas import Grid, ParametricThreat
from thermur.environment.wrf     import WrfOutput
from thermur.metrics.fire_head   import FireHead
from thermur.metrics.flight      import Flight
from thermur.metrics.trials      import summarized
from thermur.pipeline.settings   import Settings

pytestmark = mark.reads(*PACKAGED)

DRONES = 12
"""
The size of the flock `short` flies.
"""

FRAMES = 20
"""
The kept frames of a flight of `short`, 0.1 s apart.
"""


def banded(**values: float | list[float]) -> Air:
    """
    Builds air over the heights 0, 50, and 100 m, each channel holding one
    value at every height or one value per height.
    """
    return Air.from_dataset(
        Dataset(
            {
                name: (
                    Air.axes,
                    ones((2, 3, 2, 2))
                    * broadcast_to(asarray(value, dtype=float), (3,))[:, None, None]
                )
                for name, value in values.items()
            },
            coords = {
                "Time"        : [0.0, 100.0],
                "height"      : [0.0, 50.0, 100.0],
                "south_north" : [0.0, 4000.0],
                "west_east"   : [0.0, 4000.0]
            }
        )
    )


def held(composite: Composite, heights: dict[int, float] | None = None) -> Flight:
    """
    Builds a flight of the flock lying along the course, 10 m apart at 50
    m and flying east, every frame the same, where `heights` sets a drone's
    height.
    """
    positions         = full((2, FRAMES, DRONES, 3), 50.0)
    positions[..., 0] = 1000.0 + 10.0 * arange(DRONES)
    positions[..., 1] = 1000.0
    for drone, height in (heights or {}).items():
        positions[:, :, drone, 2] = height

    velocities         = full((2, FRAMES, DRONES, 3), 0.0)
    velocities[..., 0] = 10.0
    return Flight(
        composite = composite,
        frames    = flock_of(positions, velocities),
        plan      = short()
    )


@fixture(scope="module")
def composite() -> Composite:
    """
    Reads the default composite from the settings.
    """
    return Composite.from_settings(Settings())


def test_a_drone_on_an_edge_of_the_air_is_inside_the_data(composite: Composite):
    """
    Asserts that a drone on the grid's first point along every axis and one
    on its last, in air whose last snapshot falls on the last frame, count
    as inside the data and take the dose of the whole flight.
    """
    air = replace(
        banded(excess=2.0, temperature=330.0, w=4.0),
        spacing = (2.0, 50.0, 4000.0, 4000.0)
    )
    flight   = held(composite)
    cornered = tree_at(
        lambda kept: kept.frames.positions,
        flight,
        flight.frames.positions.at[:, :, :2].set(
            asarray([[0.0, 0.0, 0.0], [4000.0, 4000.0, 100.0]])
        )
    )

    scores = FireHead().scored(air, cornered)

    assert_allclose(scores.beyond_share, 0.0)
    assert_allclose(scores.outside_share, 0.0)
    assert_allclose(scores.dose_k_s, 4.0, rtol=1e-6)


@mark.parametrize(
    ("axis", "side", "spot"),
    [
        param("height", "over", (1000.0, 1000.0, 100.5), id="above"),
        param("height", "under", (1000.0, 1000.0, -0.5), id="below"),
        param("south_north", "over", (1000.0, 4000.5, 50.0), id="north"),
        param("south_north", "under", (1000.0, -0.5, 50.0), id="south"),
        param("west_east", "over", (4000.5, 1000.0, 50.0), id="east"),
        param("west_east", "under", (-0.5, 1000.0, 50.0), id="west")
    ]
)
def test_a_drone_past_an_edge_of_the_air_is_outside_the_data(
    axis      : str,
    composite : Composite,
    side      : str,
    spot      : tuple[float, float, float]
):
    """
    Asserts that a drone half a meter past one edge of the grid counts
    toward the share past that edge alone and toward the share outside the
    data, takes a missing dose and missing warm seconds, and is left out of
    the scores the drones inside the grid set.
    """
    flight  = held(composite)
    strayed = tree_at(
        lambda kept: kept.frames.positions,
        flight,
        flight.frames.positions.at[:, :, 0].set(asarray(spot))
    )

    scores = FireHead().scored(banded(excess=2.0, temperature=330.0, w=4.0), strayed)

    assert_allclose(scores.beyond_share.sel(axis=axis, side=side), 1 / DRONES)
    assert_allclose(scores.beyond_share.sum(("axis", "side")), 1 / DRONES)
    assert_allclose(scores.outside_share, 1 / DRONES)
    assert (
        scores.dose_k_s.isel(drone=0)
              .isnull()
              .all()
    )
    assert (
        scores.hot_s.isel(drone=0)
              .isnull()
              .all()
    )
    assert_allclose(scores.dose_p90_k_s, 4.0, rtol=1e-6)
    assert_allclose(scores.heat_k, 2.0, rtol=1e-6)
    assert_allclose(scores.hot_share, 1.0)
    assert_allclose(scores.rising_share, 1.0)


def test_a_drone_warm_for_part_of_its_flight_counts_as_ever_warm(composite: Composite):
    """
    Asserts that a drone climbing into warm air halfway through the flight
    reads a second there and counts toward the share that ever flies there.
    """
    air     = banded(excess=0.0, temperature=[300.0, 300.0, 330.0], w=0.0)
    flight  = held(composite)
    climbed = tree_at(
        lambda kept: kept.frames.positions,
        flight,
        flight.frames.positions.at[:, FRAMES // 2 :, 0, 2].set(100.0)
    )

    scores = FireHead().scored(air, climbed)

    assert_allclose(scores.hot_s.isel(drone=0), 1.0, rtol=1e-6)
    assert_allclose(scores.hot_share, 1 / DRONES)


def test_a_fire_head_outside_the_air_is_refused():
    """
    Asserts that the default fire head, which the sample covers, is refused
    over the smaller ground the parametric threat covers, naming the
    setting.
    """
    settings = small()
    output   = WrfOutput.from_settings(settings)

    with raises(ValueError, match="set `simulation`"):
        FireHead().flown(
            output.air,
            Composite.from_settings(settings),
            settings.plan,
            output.quiet
        )


@mark.parametrize(
    ("fire", "quiet", "lowers"),
    [
        param(
            [280.0, 300.0, 320.0, 300.0],
            [340.0, 360.0, 380.0, 360.0],
            True,
            id = "beyond-error"
        ),
        param(
            [345.0, 355.0, 365.0, 355.0],
            [350.0, 360.0, 370.0, 360.0],
            False,
            id = "within-error"
        ),
        param(
            [350.0, 360.0, 370.0, 360.0],
            [350.0, 360.0, 370.0, 360.0],
            False,
            id = "equal"
        ),
        param(
            [400.0, 420.0, 440.0, 420.0],
            [340.0, 360.0, 380.0, 360.0],
            False,
            id = "hotter"
        )
    ]
)
def test_a_fire_response_lowers_the_heat_only_beyond_the_standard_error(
    fire   : list[float],
    lowers : bool,
    quiet  : list[float]
):
    """
    Asserts that `lowers_heat` holds only where the fire path's mean 90th
    percentile dose across seeds falls below the no-fire path's by more than
    the standard error of the two means across seeds.
    """
    scores = Dataset(
        {"dose_p90_k_s": (("air", "seed"), [fire, quiet])},
        coords = {"air": ["fire", "quiet"]}
    )

    assert FireHead().lowers_heat(scores) is lowers


@mark.parametrize(
    ("fire", "quiet", "lowers"),
    [
        param(
            [300.0, 300.0, nan, nan],
            [300.0, 300.0, 400.0, 400.0],
            False,
            id = "lost-hot-seeds"
        ),
        param(
            [280.0, 300.0, 500.0, 500.0],
            [340.0, 360.0, nan, nan],
            True,
            id = "new-hot-seeds"
        ),
        param(
            [280.0, 300.0, nan, nan],
            [nan, nan, 340.0, 360.0],
            False,
            id = "no-pairs"
        ),
        param(
            [280.0, nan, nan, nan],
            [340.0, 360.0, nan, nan],
            False,
            id = "one-pair"
        )
    ]
)
def test_lowers_heat_uses_only_seeds_measured_on_both_paths(
    fire   : list[float],
    lowers : bool,
    quiet  : list[float]
):
    """
    Asserts that a seed flown wholly outside the grid on either path
    contributes no dose to either mean or its error, and that fewer than two
    shared seeds never report lower heat.
    """
    scores = Dataset(
        {"dose_p90_k_s": (("air", "seed"), [fire, quiet])},
        coords = {"air": ["fire", "quiet"]}
    )

    assert FireHead().lowers_heat(scores) is lowers


def test_a_flight_s_exposure_averages_the_air_each_drone_flew_through(
    composite: Composite
):
    """
    Asserts that the scores of a flight's exposure read the air at each
    drone's position in each frame at the frame's own time, through air
    whose excess rises by 1 K per 100 m east and per second and whose
    updraft rises by 1 m/s per 500 m east, and average the excess and the
    share of readings rising faster than the plant's 3 m/s descent bound
    over each seed's drones and frames.
    """
    slope = arange(2.0)
    grid  = ones((2, 2, 2, 2))
    air   = Air.from_dataset(
        Dataset(
            {
                "excess"      : (
                    Air.axes,
                    (100 * slope[:, None, None, None] + 40 * slope) * grid
                ),
                "temperature" : (Air.axes, 300 * grid),
                "u"           : (Air.axes, 0 * grid),
                "v"           : (Air.axes, 0 * grid),
                "w"           : (Air.axes, 8 * slope * grid)
            },
            coords = dict(
                zip(
                    Air.axes,
                    ([0.0, 100.0], [0.0, 1000.0], [0.0, 4000.0], [0.0, 4000.0])
                )
            )
        )
    )
    east = asarray(
        [[[1000.0, 2000.0], [1000.0, 2000.0]], [[1000.0, 1600.0], [3000.0, 3000.0]]]
    )

    scores = FireHead().scored(
        air,
        Flight(
            composite = composite,
            frames    = flock_of(
                east[..., None] * [1.0, 0.0, 0.0] + [0.0, 1000.0, 100.0],
                full((2, 2, 2, 3), 0.0)
            ),
            plan = short(drones=2, frame_every=50, neighbors=1)
        )
    )

    assert_allclose(scores["heat_k"], [16.5, 23.0], rtol=1e-5)
    assert_allclose(scores["rising_share"], [0.5, 0.75])


def test_a_flock_in_air_of_known_values_scores_them(composite: Composite):
    """
    Asserts that a flock holding one height in air with an excess of 2 K,
    a temperature of 330 K, and a rise of 4 m/s over the plant's descent
    bound reads the excess as its heat, the excess over its two seconds as
    its dose, two seconds in warm air, every drone warm, no time outside the
    data, and one group.
    """
    air = banded(excess=2.0, temperature=330.0, w=4.0)

    scores = FireHead().scored(air, held(composite))

    assert_allclose(scores.heat_k, 2.0, rtol=1e-6)
    assert_allclose(scores.dose_k_s, 4.0, rtol=1e-6)
    assert_allclose(scores.dose_p90_k_s, 4.0, rtol=1e-6)
    assert_allclose(scores.hot_s, 2.0, rtol=1e-6)
    assert_allclose(scores.hot_share, 1.0)
    assert_allclose(scores.hottest_k, 330.0, rtol=1e-6)
    assert_allclose(scores.rising_share, 1.0)
    assert_allclose(scores.outside_share, 0.0)
    assert_allclose(scores.largest_share, 1.0)
    assert_allclose(scores.polarization, 1.0)


def test_a_frame_after_the_last_snapshot_is_outside_the_data(composite: Composite):
    """
    Asserts that in air whose last snapshot falls 1 s into a flight of 2 s,
    the frames after it count as past the grid in time and outside the data,
    leaving each drone the dose and the warm seconds of its first second.
    """
    air = replace(
        banded(excess=2.0, temperature=330.0, w=4.0),
        spacing = (1.0, 50.0, 4000.0, 4000.0)
    )

    scores = FireHead().scored(air, held(composite))

    assert_allclose(scores.beyond_share.sel(axis="Time", side="over"), 0.5)
    assert_allclose(scores.beyond_share.sum(("axis", "side")), 0.5)
    assert_allclose(scores.outside_share, 0.5)
    assert_allclose(scores.dose_k_s, 2.0, rtol=1e-6)
    assert_allclose(scores.hot_s, 1.0, rtol=1e-6)
    assert_allclose(scores.heat_k, 2.0, rtol=1e-6)


def test_a_seed_wholly_outside_the_air_is_missing_from_the_means(composite: Composite):
    """
    Asserts that a seed whose flock flies above the grid throughout spends
    all of its time outside the data and scores a missing value for every
    reading of the air, so the mean across seeds is the other seed's score
    with no error, and the doses across seeds are the other seed's.
    """
    flight = held(composite)
    lifted = tree_at(
        lambda kept: kept.frames.positions,
        flight,
        flight.frames.positions.at[0, :, :, 2].set(500.0)
    )
    read = ["dose_p90_k_s", "heat_k", "hot_share", "hottest_k", "rising_share"]

    scores  = FireHead().scored(banded(excess=2.0, temperature=330.0, w=4.0), lifted)
    summary = summarized(scores[read].to_array("measure"))

    assert_allclose(scores.outside_share, [1.0, 0.0])
    assert (
        scores[[*read, "dose_k_s", "hot_s"]]
        .isel(seed=0)
        .to_array()
        .isnull()
        .all()
    )
    assert_allclose(
        summary["mean"].sel(measure=read),
        [4.0, 2.0, 1.0, 330.0, 1.0],
        rtol = 1e-6
    )
    assert_allclose(summary["error"], 0.0, atol=1e-6)
    assert_allclose(scores.dose_spread_k_s, 4.0, rtol=1e-6)


@mark.parametrize(
    ("step", "past"),
    [
        param(-1, 0.0, id="under"),
        param(0, 0.0, id="at"),
        param(1, 1.0, id="past")
    ]
)
def test_air_is_warm_and_rising_only_past_each_bound(
    composite : Composite,
    past      : float,
    step      : int
):
    """
    Asserts that air one single-precision step under the warm limit and the
    plant's descent bound, and air holding both bounds at every point, set
    no warm seconds, no warm share, and no rising share, and read no warmer
    than the limit, whereas air one step past both bounds sets them all.
    """
    head  = FireHead()
    limit = float32(head.warm_k)
    bound = float32(composite.plant.descent_m_s)
    air   = banded(
        excess      = 0.0,
        temperature = nextafter(limit, limit + step),
        w           = nextafter(bound, bound + step)
    )

    scores = head.scored(air, held(composite))

    assert_allclose(scores.hot_s, 2.0 * past)
    assert_allclose(scores.hot_share, past)
    assert_allclose(scores.rising_share, past)
    assert bool((scores.hottest_k > head.warm_k).all()) is bool(past)


def test_each_frame_reads_the_air_at_its_own_time(composite: Composite):
    """
    Asserts that each frame reads the air at the time it was kept, in air
    whose excess rises by 1 K each second.
    """
    still = banded(excess=0.0)
    air   = tree_at(lambda sky: sky.channels, still, still.channels.at[:, 1].set(100.0))

    assert_allclose(
        FireHead().read(air, held(composite))["excess"],
        broadcast_to(short().times[:, None], (2, FRAMES, DRONES)),
        rtol = 1e-5
    )


def test_the_dose_sums_each_drones_excess_over_its_flight(composite: Composite):
    """
    Asserts that two drones flying 25 m higher in air whose excess rises
    with height read 3 K against the others' 2 K, taking doses of 6 and 4 K
    s, a mean heat over every drone's time, a 90th percentile dose between
    the two within a seed, and a median, 90th percentile, and largest dose
    over both seeds' drones.
    """
    air = banded(excess=[0.0, 2.0, 4.0], temperature=300.0, w=0.0)

    scores = FireHead().scored(air, held(composite, {0: 75.0, 1: 75.0}))

    assert_allclose(scores.dose_k_s.isel(drone=slice(0, 2)), 6.0, rtol=1e-6)
    assert_allclose(scores.dose_k_s.isel(drone=slice(2, None)), 4.0, rtol=1e-6)
    assert_allclose(scores.dose_p90_k_s, 5.8, rtol=1e-6)
    assert_allclose(scores.dose_spread_k_s, [4.0, 6.0, 6.0], rtol=1e-6)
    assert_allclose(scores.heat_k, (10 * 2 + 2 * 3) / DRONES, rtol=1e-6)


def test_the_fire_and_the_air_with_no_fire_are_flown_over_the_same_seeds():
    """
    Asserts that the scores come by the air flown through and by seed, and
    that the default composite, which reads no fire, flies both paths alike
    over ground the front crosses within the flight, so each spends time
    inside the data and takes the same heat and dose in the fire's air.
    """
    settings = small().model_copy(
        update = {
            "threat": ParametricThreat(
                edge_m = 10.0,
                grid   = Grid(
                    columns   = 8,
                    levels    = 10,
                    rows      = 8,
                    snapshots = 2
                ),
                speed_m_s = 5.0
            )
        }
    )
    output = WrfOutput.from_settings(settings)

    scores = FireHead(center_m=(60.0, 140.0)).flown(
        output.air,
        Composite.from_settings(settings),
        settings.plan,
        output.quiet
    )

    assert scores.air.values.tolist() == ["fire", "quiet"]
    assert scores.sizes["seed"] == settings.plan.seeds
    assert (scores.outside_share < 1).all()
    assert (scores.heat_k.sel(air="quiet") > 0).all()
    assert_allclose(scores.heat_k.sel(air="quiet"), scores.heat_k.sel(air="fire"))
    assert_allclose(scores.dose_k_s.sel(air="quiet"), scores.dose_k_s.sel(air="fire"))
    assert_allclose(
        scores.polarization.sel(air="fire"),
        scores.polarization.sel(air="quiet")
    )
    assert not bool(scores.lowers_heat)


def test_the_flock_flies_from_the_fire_head_under_the_moved_roost(
    composite   : Composite,
    monkeypatch : MonkeyPatch
):
    """
    Asserts that both flights fly the launch and the roost moved to the fire
    head, through the fire's air and then the air with none, and that both
    are scored in the fire's air.
    """
    head  = FireHead(center_m=(10.0, 20.0))
    fire  = banded(excess=2.0, temperature=330.0, w=0.0)
    quiet = banded(excess=0.0, temperature=300.0, w=0.0)
    flown = []
    monkeypatch.setattr(
        Flight,
        "flown",
        lambda air, housing, launch: flown.append((air, housing, launch)) or held(
            composite = housing
        )
    )

    assert_allclose(
        head.flown(fire, composite, short(), quiet).heat_k,
        2.0,
        rtol = 1e-6
    )

    assert [sky for sky, _, _ in flown] == [fire, quiet]
    assert {housing.roost.center_m for _, housing, _ in flown} == {(10.0, 20.0)}
    assert {launch for _, _, launch in flown} == {head.plan_at(short())}


def test_the_launch_and_the_roost_move_to_the_fire_head(composite: Composite):
    """
    Asserts that the plan keeps its launch height at the new center, and
    that the composite keeps every slot but the roost's center.
    """
    head = FireHead(center_m=(10.0, 20.0))

    moved = head.composite_at(composite)

    assert FireHead().center_m == (1700.0, 5460.0)
    assert head.plan_at(short(center_m=(1.0, 2.0, 30.0))).center_m == (10.0, 20.0, 30.0)
    assert moved.roost.center_m == (10.0, 20.0)
    assert moved.roost.radius_m == composite.roost.radius_m
    assert moved.cohesion is composite.cohesion
