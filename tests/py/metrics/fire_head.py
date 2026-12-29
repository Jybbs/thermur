"""
Pins `FireHead`, meaning that the launch and the roost move to the fire
head, that a flock held in air of known values scores the heat, the dose,
the warm seconds, the rising air, and the time outside the data those values
give, and that the sample's air and the air with no fire are flown over the
same seeds, both paths scored in the fire's air.
"""

from common.declarations import PACKAGED
from common.drones       import flock_of, short, small
from contextlib          import AbstractContextManager, nullcontext
from dataclasses         import replace
from equinox             import tree_at
from numpy               import (
    arange,
    asarray,
    broadcast_to,
    float32,
    full,
    nan,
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


def banded(
    placed   : dict[str, list[float]] | None = None,
    **values : float | list[float]
) -> Air:
    """
    Builds air over two snapshots 100 s apart, the heights 0, 50, and 100 m,
    and two rows and two columns 4,000 m apart, or over the points `placed`
    holds along an axis, each channel holding one value at every height or
    one value per height.
    """
    points = {
        "Time"        : [0.0, 100.0],
        "height"      : [0.0, 50.0, 100.0],
        "south_north" : [0.0, 4000.0],
        "west_east"   : [0.0, 4000.0]
    } | (placed or {})
    shape = tuple(len(points[axis]) for axis in Air.axes)
    return Air.from_dataset(
        Dataset(
            {
                name: (
                    Air.axes,
                    ones(shape)
                    * broadcast_to(asarray(value, dtype=float), shape[1:2])[
                        :, None, None
                    ]
                )
                for name, value in values.items()
            },
            coords = points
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


def test_a_cooler_fire_flight_across_seeds_sets_lowers_heat(
    composite   : Composite,
    monkeypatch : MonkeyPatch
):
    """
    Asserts that `flown` sets `lowers_heat` where the fire path flies
    lower in cooler air than the no-fire path across two seeds, placing its
    mean 90th percentile dose more than a standard error below the no-fire
    path's.
    """
    fire  = banded(excess=[0.0, 2.0, 4.0], temperature=300.0, w=0.0)
    quiet = banded(excess=0.0, temperature=300.0, w=0.0)

    def at_heights(air: Air, housing: Composite, *_: object) -> Flight:
        flight = held(housing)
        return tree_at(
            lambda kept: kept.frames.positions,
            flight,
            flight.frames.positions.at[:, :, :, 2].set(
                asarray((25.0, 50.0) if air is fire else (75.0, 100.0))[:, None, None]
            )
        )

    monkeypatch.setattr(Flight, "flown", at_heights)

    scores = FireHead(center_m=(10.0, 20.0)).flown(fire, composite, short(), quiet)

    assert_allclose(scores.dose_p90_k_s.sel(air="fire"), [2.0, 4.0], rtol=1e-6)
    assert_allclose(scores.dose_p90_k_s.sel(air="quiet"), [6.0, 8.0], rtol=1e-6)
    assert bool(scores.lowers_heat) is True


def test_a_drone_on_an_edge_of_the_air_is_inside_the_data(composite: Composite):
    """
    Asserts that a drone on the grid's first point along every axis and one
    on its last, in air whose last snapshot falls on the last frame, count
    as inside the data and take the dose of the whole flight.
    """
    air = banded(
        excess      = 2.0,
        placed      = {"Time": [0.0, 2.0]},
        temperature = 330.0,
        w           = 4.0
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


@fixture(scope="module")
def composite() -> Composite:
    """
    Reads the default composite from the settings.
    """
    return Composite.from_settings(Settings())


@mark.parametrize(
    ("axis", "point", "side", "spot"),
    [
        param("height", 50.0, "over", (1000.0, 1000.0, 50.5), id="above"),
        param("height", 50.0, "under", (1000.0, 1000.0, 49.5), id="below"),
        param("south_north", 1000.0, "over", (1000.0, 1000.5, 50.0), id="north"),
        param("south_north", 1000.0, "under", (1000.0, 999.5, 50.0), id="south")
    ]
)
def test_a_drone_off_the_one_point_an_axis_holds_is_outside_the_data(
    axis      : str,
    composite : Composite,
    point     : float,
    side      : str,
    spot      : tuple[float, float, float]
):
    """
    Asserts that in air holding one point along an axis, at the flock's own
    height or northing, a drone half a meter off that point counts toward
    the share past it alone and toward the share outside the data and takes
    a missing dose, while each drone on the point takes the dose of the
    whole flight.
    """
    air = banded(
        excess      = 2.0,
        placed      = {axis: [point]},
        temperature = 330.0,
        w           = 4.0
    )
    flight  = held(composite)
    strayed = tree_at(
        lambda kept: kept.frames.positions,
        flight,
        flight.frames.positions.at[:, :, 0].set(asarray(spot))
    )

    scores = FireHead().scored(air, strayed)

    assert_allclose(scores.beyond_share.sel(axis=axis, side=side), 1 / DRONES)
    assert_allclose(scores.beyond_share.sum(("axis", "side")), 1 / DRONES)
    assert_allclose(scores.outside_share, 1 / DRONES)
    assert (
        scores.dose_k_s.isel(drone=0)
              .isnull()
              .all()
    )
    assert_allclose(scores.dose_k_s.isel(drone=slice(1, None)), 4.0, rtol=1e-6)


def test_a_drone_warm_for_part_of_its_flight_counts_as_ever_warm(composite: Composite):
    """
    Asserts that a drone climbing into warm air halfway through the flight
    reads a second there, counts toward the share that ever flies there, and
    sets the warmest air the flight reads, over the cooler air every other
    reading holds.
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
    assert_allclose(scores.hottest_k, 330.0, rtol=1e-6)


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


def test_a_fire_head_off_the_one_row_the_air_holds_is_refused(composite: Composite):
    """
    Asserts that the default fire head is refused over air holding one
    row, 20 m north of the southern edge, though the columns reach past its
    easting, since the air is measured on that row alone.
    """
    air = banded(
        excess      = 2.0,
        placed      = {"south_north": [20.0]},
        temperature = 330.0,
        u           = 0.0,
        v           = 0.0,
        w           = 0.0
    )

    with raises(ValueError, match="falls outside the air"):
        FireHead().flown(air, composite, short(), air)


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


def test_a_flight_wholly_outside_the_air_scores_no_reading(composite: Composite):
    """
    Asserts that a flight whose every seed flies above the grid throughout
    spends all of its time outside the data, past the grid's highest point,
    and scores a missing value for every reading of the air, the doses
    across seeds included, while the scores of the flock's own motion stand.
    """
    flight = held(composite, dict.fromkeys(range(DRONES), 500.0))

    scores = FireHead().scored(banded(excess=2.0, temperature=330.0, w=4.0), flight)

    assert_allclose(scores.outside_share, 1.0)
    assert_allclose(scores.beyond_share.sel(axis="height", side="over"), 1.0)
    assert (
        scores[
            [
                "dose_k_s", "dose_p90_k_s", "dose_spread_k_s", "heat_k",
                "hot_s", "hot_share", "hottest_k", "rising_share"
            ]
        ]
        .to_array()
        .isnull()
        .all()
    )
    assert_allclose(scores.largest_share, 1.0)
    assert_allclose(scores.polarization, 1.0)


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
            [299.0, 301.0, nan],
            [300.0, 302.0, 500.0],
            False,
            id = "exactly-one-standard-error-on-shared-seeds"
        ),
        param(
            [299.0, 301.0],
            [300.0, 302.001],
            True,
            id = "just-over-one-standard-error"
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
        ),
        param(
            [280.0, 300.0, nan, 300.0],
            [340.0, 360.0, 380.0, 360.0],
            True,
            id = "beyond-error-on-shared-seeds"
        ),
        param(
            [10.0, 11.0, nan, nan],
            [9.0, 10.0, 90.0, 100.0],
            False,
            id = "hotter-on-shared-seeds"
        ),
        param(
            [10.0],
            [500.0],
            False,
            id = "one-seed"
        ),
        param(
            [10.0, 11.0, nan],
            [500.0, nan, 600.0],
            False,
            id = "one-shared-seed"
        ),
        param(
            [10.0, 11.0, nan, nan],
            [nan, nan, 90.0, 100.0],
            False,
            id = "no-shared-seed"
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
    percentile dose falls below the no-fire path's by more than the standard
    error of the two means, each read across the seeds both paths score a
    dose in, so a seed missing from one path counts toward neither mean and
    two paths sharing fewer than two seeds lower nothing.
    """
    scores = Dataset(
        {"dose_p90_k_s": (("air", "seed"), [fire, quiet])},
        coords = {"air": ["fire", "quiet"]}
    )

    assert FireHead().lowers_heat(scores) is lowers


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
    air = banded(
        excess      = 2.0,
        placed      = {"Time": [0.0, 1.0]},
        temperature = 330.0,
        w           = 4.0
    )

    scores = FireHead().scored(air, held(composite))

    assert_allclose(scores.beyond_share.sel(axis="Time", side="over"), 0.5)
    assert_allclose(scores.beyond_share.sum(("axis", "side")), 0.5)
    assert_allclose(scores.outside_share, 0.5)
    assert_allclose(scores.dose_k_s, 2.0, rtol=1e-6)
    assert_allclose(scores.hot_s, 1.0, rtol=1e-6)
    assert_allclose(scores.heat_k, 2.0, rtol=1e-6)


@mark.parametrize(
    ("step", "flown"),
    [
        param(0, nullcontext(), id="on-the-column"),
        param(1, raises(ValueError, match="falls outside the air"), id="past-it")
    ]
)
def test_a_fire_head_is_flown_up_to_the_last_column_an_output_places(
    composite   : Composite,
    flown       : AbstractContextManager,
    monkeypatch : MonkeyPatch,
    step        : int
):
    """
    Asserts that a fire head on the easternmost column a WRF output places,
    at 139.65 m on four columns 39.9 m apart, where the first spacing steps
    out to a point short of the column, is flown, and that a fire head one
    double-precision step east of the column is refused.
    """
    output = WrfOutput.from_threat(
        ParametricThreat(
            edge_m = 10.0,
            grid   = Grid(
                columns   = 4,
                levels    = 10,
                rows      = 2,
                snapshots = 2,
                spacing_m = 39.9
            ),
            speed_m_s = 0.0
        ),
        crop = small().crop
    )
    air  = output.air
    east = float(output.dataset.west_east[-1])
    head = FireHead(center_m=(float(nextafter(east, east + step)), 19.95))
    monkeypatch.setattr(Flight, "flown", lambda sky, housing, launch: held(housing))

    with flown:
        assert head.flown(air, composite, short(), air).air.values.tolist() == [
            "fire", "quiet"
        ]


@mark.parametrize(
    ("moved", "flown"),
    [
        param(True, nullcontext(), id="on-the-moved-column"),
        param(
            False,
            raises(ValueError, match="falls outside the air"),
            id = "on-the-old-column"
        )
    ]
)
def test_a_fire_head_is_flown_up_to_the_last_column_air_built_anew_holds(
    composite   : Composite,
    flown       : AbstractContextManager,
    monkeypatch : MonkeyPatch,
    moved       : bool
):
    """
    Asserts that air whose two columns 33.3 m apart are moved one
    double-precision step west is flown on its moved easternmost column, and
    refuses a fire head on the old one, at 49.949999999999996 m, one step
    east of the moved one.
    """
    air = banded(
        excess      = 2.0,
        placed      = {"west_east": [16.65, 16.65 + 33.3]},
        temperature = 330.0,
        u           = 0.0,
        v           = 0.0,
        w           = 0.0
    )
    west    = float(nextafter(16.65, 0.0))
    shifted = replace(air, points=(*air.points[:3], (west, west + 33.3)))
    head    = FireHead(center_m=((west if moved else 16.65) + 33.3, 1000.0))
    monkeypatch.setattr(Flight, "flown", lambda sky, housing, launch: held(housing))

    with flown:
        assert head.flown(shifted, composite, short(), shifted).air.values.tolist() == [
            "fire", "quiet"
        ]


@mark.parametrize(
    ("interval_s", "snapshots", "outside"),
    [
        param(0.3, 6, 0.25, id="frame-on-the-last-snapshot"),
        param(0.1, 4, 0.9, id="frame-a-step-past-the-last-snapshot")
    ]
)
def test_a_frame_is_inside_the_data_up_to_the_last_snapshot_an_output_places(
    composite  : Composite,
    interval_s : float,
    outside    : float,
    snapshots  : int
):
    """
    Asserts that a flight of 20 frames 0.1 s apart through the air of a WRF
    output counts the frame at 1.5 s as inside the data where the last of
    six snapshots falls at 1.5 s, short of which the first spacing steps
    out, leaving the five later frames outside, and counts the frame at 0.3
    s as outside where the last of four snapshots falls one single-precision
    step under it, past which the first spacing steps out, leaving two
    frames inside.
    """
    output = WrfOutput.from_threat(
        ParametricThreat(
            grid = Grid(
                columns    = 32,
                interval_s = interval_s,
                levels     = 10,
                rows       = 32,
                snapshots  = snapshots
            )
        ),
        crop = small().crop
    )

    scores = FireHead().scored(output.air, held(composite))

    assert_allclose(scores.beyond_share.sel(axis="Time", side="over"), outside)
    assert_allclose(scores.beyond_share.sum(("axis", "side")), outside)
    assert_allclose(scores.outside_share, outside)


@mark.parametrize("dtype", ["float32", "float16", "int32"])
def test_a_frame_past_the_last_snapshot_reads_no_rising_air_at_any_precision(
    composite : Composite,
    dtype     : str
):
    """
    Asserts that a flight of 20 frames 0.1 s apart through the air of a
    WRF output whose last of four snapshots falls one single-precision step
    under 0.3 s, and the only one rising past the plant's descent bound,
    leaves the frames from 0.3 s outside the data and reads no rising air
    in the two frames inside it, whether the positions are held in single
    precision, half precision, or whole meters.
    """
    air = WrfOutput.from_threat(
        ParametricThreat(
            grid = Grid(
                columns    = 32,
                interval_s = 0.1,
                levels     = 10,
                rows       = 32,
                snapshots  = 4
            )
        ),
        crop = small().crop
    ).air
    rising = tree_at(
        lambda sky: sky.channels,
        air,
        air.channels.at[air.names.index("w")].set(
            asarray([3.0, 3.0, 3.0, 4.0], dtype=float32)[:, None, None, None]
        )
    )
    flight = held(composite)
    placed = tree_at(
        lambda kept: kept.frames.positions,
        flight,
        flight.frames.positions.astype(dtype)
    )

    scores = FireHead().scored(rising, placed)

    assert_allclose(scores.beyond_share.sel(axis="Time", side="over"), 0.9)
    assert_allclose(scores.outside_share, 0.9)
    assert_allclose(scores.rising_share, 0.0)


@mark.parametrize(
    ("placed", "height", "outside"),
    [
        param({"height": [20.3, 40.3, 60.3]}, 20.3, 0.0, id="first-height"),
        param({"height": [20.2, 40.2, 60.2]}, 60.2, 0.0, id="last-height"),
        param({"Time": [0.0, 0.1]}, 50.0, 0.95, id="last-snapshot"),
        param({"height": [100.0, 50.0, 0.0]}, 50.0, 0.0, id="descending-heights")
    ]
)
def test_a_flock_on_a_point_of_the_grid_is_inside_the_data(
    composite : Composite,
    height    : float,
    outside   : float,
    placed    : dict[str, list[float]]
):
    """
    Asserts that a flock on a point of the grid counts as inside the data
    and takes the dose of the frames the grid covers, where single precision
    rounds the grid's first height below it, its last height above it, or
    the first frame's time past a last snapshot 0.1 s in, and where the
    grid's heights descend.
    """
    air = banded(
        excess      = 2.0,
        placed      = placed,
        temperature = 330.0,
        w           = 4.0
    )
    flight = held(composite, dict.fromkeys(range(DRONES), height))

    scores = FireHead().scored(air, flight)

    assert_allclose(scores.outside_share, outside)
    assert_allclose(scores.dose_k_s, 4.0 * (1 - outside), rtol=1e-6)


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


def test_a_split_flock_scores_its_largest_group_and_polarization_separately(
    composite: Composite
):
    """
    Asserts that nine drones clustered within `reach_m` flying east and
    three strays placed farther than `reach_m` apart flying west score a
    largest-group share of 0.75 and a polarization of 0.5, distinct from
    each other and from one.
    """
    flight = held(composite)
    split  = tree_at(
        lambda kept: (kept.frames.positions, kept.frames.velocities),
        flight,
        (
            flight.frames.positions.at[:, :, 9:, 1].set(1000.0 + 200.0 * arange(1, 4)),
            flight.frames.velocities.at[:, :, 9:, 0].set(-10.0)
        )
    )

    scores = FireHead().scored(banded(excess=2.0, temperature=330.0, w=4.0), split)

    assert_allclose(scores.outside_share, 0.0)
    assert_allclose(scores.largest_share, 0.75)
    assert_allclose(scores.polarization, 0.5)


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


def test_the_dose_sums_each_drones_excess_over_its_flight(composite: Composite):
    """
    Asserts that drones flying 50 m and 25 m higher in air whose excess
    rises with height read 4 K and 3 K against the others' 2 K, taking
    doses of 8, 6, and 4 K s, a mean heat over every drone's time, a 90th
    percentile dose between the lower doses within a seed, and distinct
    median, 90th percentile, and largest doses over both seeds' drones.
    """
    air = banded(excess=[0.0, 2.0, 4.0], temperature=300.0, w=0.0)

    scores = FireHead().scored(air, held(composite, {0: 100.0, 1: 75.0}))

    assert_allclose(scores.dose_k_s.isel(drone=0), 8.0, rtol=1e-6)
    assert_allclose(scores.dose_k_s.isel(drone=1), 6.0, rtol=1e-6)
    assert_allclose(scores.dose_k_s.isel(drone=slice(2, None)), 4.0, rtol=1e-6)
    assert_allclose(scores.dose_p90_k_s, 5.8, rtol=1e-6)
    assert_allclose(scores.dose_spread_k_s.coords["quantile"], [0.5, 0.9, 1.0])
    assert_allclose(scores.dose_spread_k_s, [4.0, 6.0, 8.0], rtol=1e-6)
    assert_allclose(scores.heat_k, (10 * 2 + 3 + 4) / DRONES, rtol=1e-6)


def test_the_fire_and_the_air_with_no_fire_are_flown_over_the_same_seeds():
    """
    Asserts that the scores come by the air flown through and by seed, and
    that the default composite, which reads no fire, flies both paths alike
    over ground the front crosses within the flight, advancing 40 m each
    second to reach the launch's column 1.5 s into the 2 s the two snapshots
    span, so each spends time inside the data and takes the same heat and
    dose in the fire's air.
    """
    settings = small().model_copy(
        update = {
            "threat": ParametricThreat(
                edge_m = 10.0,
                grid   = Grid(
                    columns    = 8,
                    interval_s = 2.0,
                    levels     = 10,
                    rows       = 8,
                    snapshots  = 2
                ),
                speed_m_s = 40.0
            )
        }
    )
    head   = FireHead(center_m=(60.0, 140.0))
    output = WrfOutput.from_settings(settings)

    scores = head.flown(
        output.air,
        Composite.from_settings(settings),
        settings.plan,
        output.quiet
    )

    assert (
        output.burning.sel(west_east=head.center_m[0])
              .all("south_north")
              .values
              .tolist()
    ) == [False, True]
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
