"""
Pins `Air`, meaning the grid it lays a dataset's channels out on, the values
it clips and the spacings it refuses, the readings `sampled` interpolates at
each drone's position and time, and the still air `Air.still` builds.
"""

from equinox       import filter_jit
from jax           import numpy
from numpy         import arange, finfo, inf
from numpy.testing import assert_allclose, assert_array_equal
from pytest        import Subtests, fixture, mark, param, raises
from xarray        import DataArray, Dataset

from thermur.environment.air import Air


def linear(**coordinates: list[float]) -> DataArray:
    """
    Lays out a field equal to the time plus twice the height, three times
    the northing, and four times the easting at every point of the grid
    `coordinates` places along each of `Air.axes`.
    """
    grid = {axis: DataArray(
        coordinates[axis],
        coords = {axis: coordinates[axis]},
        dims   = axis
    ) for axis in Air.axes}
    return (
        grid["Time"]
        + 2 * grid["height"]
        + 3 * grid["south_north"]
        + 4 * grid["west_east"]
    ).transpose(*Air.axes)


@fixture
def air() -> Air:
    """
    Lays out the linear field as the channel `linear` and its negation as
    `negated`, on snapshots 10 s apart, heights 5 m apart, and rows and
    columns 40 m apart.
    """
    field = linear(
        Time        = [0.0, 10.0],
        height      = [5.0, 10.0, 15.0],
        south_north = [20.0, 60.0],
        west_east   = [20.0, 60.0, 100.0]
    )
    return Air.from_dataset(Dataset({"linear": field, "negated": -field}))


def test_air_clips_an_infinite_value_to_half_the_largest_finite_one():
    """
    Asserts that an infinite value becomes half the largest finite value in
    single precision, keeping its sign.
    """
    coordinates = {
        "Time"        : [0.0],
        "height"      : [5.0],
        "south_north" : [20.0],
        "west_east"   : [20.0, 60.0]
    }
    field = linear(**coordinates).copy(data=[[[[inf, -inf]]]])

    channels = Air.from_dataset(Dataset({"field": field})).channels

    bound = finfo("float32").max / 2
    assert channels.ravel().tolist() == [bound, -bound]


def test_air_lays_each_variable_out_as_a_channel_on_the_grid(air: Air):
    """
    Asserts that each data variable becomes one channel in the order the
    dataset holds them, on the grid whose first point and spacing along each
    axis the coordinates set.
    """
    assert air.names == ("linear", "negated")
    assert air.channels.shape == (2, 2, 3, 2, 3)
    assert air.channels.dtype == numpy.float32
    assert (
        air.origin, air.spacing
    ) == ((0.0, 5.0, 20.0, 20.0), (10.0, 5.0, 40.0, 40.0))


def test_air_refuses_unevenly_spaced_points():
    """
    Asserts that points spaced unevenly along an axis are refused, naming
    the axis, since the grid holds one spacing per axis.
    """
    field = linear(
        Time        = [0.0],
        height      = [5.0, 10.0, 20.0],
        south_north = [20.0],
        west_east   = [20.0]
    )

    with raises(ValueError, match=r"\['height'\] are unevenly spaced"):
        Air.from_dataset(Dataset({"field": field}))


def test_air_spreads_a_variable_along_an_axis_it_lacks():
    """
    Asserts that a variable lacking one of the axes takes the same value
    along it, and that an axis holding one point takes a spacing of one.
    """
    coordinates = {
        "Time"        : [0.0],
        "height"      : [5.0, 10.0],
        "south_north" : [20.0],
        "west_east"   : [20.0]
    }
    field  = linear(**coordinates)
    ground = field.isel(drop=True, height=0)

    air = Air.from_dataset(Dataset({"field": field, "ground": ground}))

    assert air.spacing == (1.0, 5.0, 1.0, 1.0)
    assert_allclose(air.channels[1, 0, :, 0, 0], [ground.item()] * 2)


def test_integer_positions_keep_the_fractional_time_of_the_reading():
    """
    Asserts that a drone on a whole meter reads both the value and the slope
    halfway between the snapshots.
    """
    grid  = linear(**{axis: [0.0, 1.0] for axis in Air.axes})
    field = (grid.Time * grid.west_east).broadcast_like(grid)
    air   = Air.from_dataset(Dataset({"excess": field}))
    spots = numpy.array([[1, 0, 0]])

    assert_array_equal(air.sampled(spots, 0.5)["excess"], [0.5])
    assert_array_equal(air.rates(-spots, spots, 0.5)["excess"], [0.5])


def test_rates_cancel_opposing_slopes_within_one_axis():
    """
    Asserts that the reading at 7 m north holds steady between a cooling
    edge at -7 K/s and a warming edge at 6 K/s, 13 m apart. A separate
    channel warming slowly at both edges keeps its positive rate.
    """
    grid = linear(
        Time        = [0.0, 1.0],
        height      = [0.0],
        south_north = [0.0, 13.0],
        west_east   = [0.0]
    )
    field = (8 + grid.Time * (grid.south_north - 7)).broadcast_like(grid)
    air   = Air.from_dataset(Dataset({"excess": field, "slow": grid / 2**24}))

    rates = filter_jit(air.rates)(
        numpy.array([[1.0, 0.0, 0.0]]),
        numpy.array([[0.0, 7.0, 0.0]]),
        0.5
    )

    assert_array_equal(rates["excess"], [0.0])
    assert_array_equal(rates["slow"], [1 / 2**24])


def test_rates_follow_the_entered_cell_at_each_grid_plane():
    """
    Asserts that the eastward slope changes from one to three at the middle
    column, and motion out of either end holds the edge value.
    """
    grid = linear(
        Time        = [0.0],
        height      = [0.0],
        south_north = [0.0],
        west_east   = [0.0, 1.0, 2.0]
    )

    rates = filter_jit(Air.from_dataset(Dataset({"excess": (grid / 4)**2})).rates)(
        numpy.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]] * 3),
        numpy.array([[x, 0.0, 0.0] for x in (0, 0, 1, 1, 2, 2)]),
        0.0
    )

    assert_array_equal(rates["excess"], [1, 0, 3, -1, 0, -3])


@mark.parametrize(
    ("position", "ground", "expected"),
    [
        param([10.0, 40.0, 7.5], [10.0, 0.0, 0.0], 0.0, id="west-flying-east"),
        param([500.0, 40.0, 7.5], [-10.0, 0.0, 0.0], 0.0, id="east-flying-west"),
        param([40.0, -100.0, 7.5], [0.0, 10.0, 0.0], 0.0, id="south-flying-north"),
        param([40.0, 70.0, 7.5], [0.0, -10.0, 0.0], 0.0, id="north-flying-south"),
        param([40.0, 40.0, 2.5], [0.0, 0.0, 5.0], 0.0, id="below-climbing"),
        param([40.0, 40.0, 50.0], [0.0, 0.0, -5.0], 0.0, id="above-descending"),
        param(
            [10.0, 40.0, 7.5],
            [10.0, 10.0, 0.0],
            30.0,
            id = "west-flying-northeast-reads-the-northward-slope"
        )
    ]
)
def test_rates_hold_the_edge_value_for_a_drone_flying_in_from_outside_the_grid(
    expected : float,
    ground   : list[float],
    position : list[float]
):
    """
    Asserts that a drone outside the grid and flying toward it reads no
    change along the axis it lies outside on, where its reading holds the
    edge value, in a field sloping 4 K/m east, 3 K/m north, and 2 K/m up,
    and still reads the slope along an axis it lies inside on.
    """
    field = linear(
        Time        = [0.0],
        height      = [5.0, 10.0, 15.0],
        south_north = [20.0, 60.0],
        west_east   = [20.0, 60.0, 100.0]
    )

    rates = filter_jit(Air.from_dataset(Dataset({"excess": field})).rates)(
        numpy.array([ground]),
        numpy.array([position]),
        0.0
    )

    assert_array_equal(rates["excess"], [expected])


def test_rates_interpolate_each_slope_on_the_other_axes():
    """
    Asserts that for time times easting plus height times northing, the
    warming rate equals the easting, and each spatial slope varies with the
    other coordinate in its product.
    """
    grid  = linear(**{axis: [0.0, 1.0] for axis in Air.axes})
    field = grid.Time * grid.west_east + grid.height * grid.south_north

    rates = filter_jit(Air.from_dataset(Dataset({"excess": field})).rates)(
        numpy.array([[2.0, -1.0, 3.0]]),
        numpy.array([[0.25, 0.5, 0.75]]),
        0.125
    )

    assert_array_equal(rates["excess"], [0.25 + 2 * 0.125 - 0.75 + 3 * 0.5])


def test_rates_stay_zero_when_motion_cancels_the_warming():
    """
    Asserts that two drones moving along paths of constant temperature
    between grid points read exactly zero change, while a stationary drone
    at the same point reads the full warming of one kelvin per second.
    """
    field  = linear(**{axis: [0.0, 1.0] for axis in Air.axes})
    air    = Air.from_dataset(Dataset({"excess": field}))
    ground = numpy.array([[-1, 1, 0], [0, -1, 1], [0, 0, 0]])

    rates = filter_jit(air.rates)(ground, numpy.full((3, 3), 0.7), 0.3)

    assert_array_equal(rates["excess"], [0.0, 0.0, 1.0])


def test_rates_stay_zero_when_motion_cancels_warming_on_a_non_unit_grid():
    """
    Asserts that motion west and north cancels warming of 1/64 K/s exactly,
    even when the grid velocities round in single precision.
    """
    field = linear(
        Time        = [0.0, 15.0],
        height      = [20.0, 40.0],
        south_north = [20.0, 60.0],
        west_east   = [20.0, 60.0]
    )

    rates = filter_jit(Air.from_dataset(Dataset({"excess": field / 64})).rates)(
        numpy.array([[-10.0, 13.0, 0.0]]),
        numpy.array([[40.0, 40.0, 30.0]]),
        7.5
    )

    assert_array_equal(rates["excess"], [0.0])


def test_sampling_counts_time_from_the_first_snapshot():
    """
    Asserts that a drone reads the snapshot at its time since the grid's
    first one, whatever time the first holds, and that a grid whose first
    snapshot is at 0 s reads the time as given.
    """
    spots  = numpy.array([[40.0, 30.0, 7.5]])
    fields = [
        linear(
            Time        = [start, start + 10.0],
            height      = [5.0, 10.0],
            south_north = [20.0, 60.0],
            west_east   = [20.0, 60.0]
        )
        for start in (0.0, 4680.0)
    ]

    readings = [
        Air.from_dataset(Dataset({"field": field})).sampled(spots, 4.0)["field"]
        for field in fields
    ]

    assert_allclose(readings[0], [4.0 + 2 * 7.5 + 3 * 30.0 + 4 * 40.0])
    assert_allclose(readings[1], readings[0] + 4680.0)


def test_sampling_holds_every_reading_over_clipped_values_finite(subtests: Subtests):
    """
    Asserts that each reading over a grid holding only clipped values, or
    clipped values beside finite ones, stays finite, along a diagonal whose
    weights round a sum of the largest finite value past it.
    """
    field = linear(
        Time        = [0.0, 15.0],
        height      = [20.0, 40.0],
        south_north = [20.0, 60.0],
        west_east   = [20.0, 60.0]
    )
    air = Air.from_dataset(
        Dataset(
            {"beside": field.where(field.west_east > 20.0, inf), "only": field * inf}
        )
    )
    along = numpy.linspace(20.0, 60.0, 41)

    readings = air.sampled(numpy.stack([along, along, along / 2 + 10], axis=1), 7.3)

    for name, reading in readings.items():
        with subtests.test(name=name):
            assert numpy.isfinite(reading).all()


def test_sampling_holds_the_edge_value_beyond_the_grid(air: Air):
    """
    Asserts that a drone outside the grid, or a time past the last snapshot,
    reads the value at the nearest edge of the grid.
    """
    readings = air.sampled(numpy.array([[500.0, -100.0, 50.0]]), 60.0)

    assert_allclose(readings["linear"], [10.0 + 2 * 15.0 + 3 * 20.0 + 4 * 100.0])


def test_sampling_interpolates_linearly_between_the_points(air: Air):
    """
    Asserts that each channel read at a drone's position between the grid's
    points takes the linear field's value there, under `jit`, in time as
    well as in space.
    """
    positions = numpy.array([[40.0, 30.0, 7.5], [90.0, 50.0, 12.0]])

    readings = filter_jit(air.sampled)(positions, 4.0)

    expected = [
        4.0 + 2 * 7.5 + 3 * 30.0 + 4 * 40.0,
        4.0 + 2 * 12.0 + 3 * 50.0 + 4 * 90.0
    ]
    assert_allclose(readings["linear"], expected, rtol=1e-6)
    assert_allclose(readings["negated"], [-value for value in expected], rtol=1e-6)


def test_sampling_reads_an_axis_of_one_point_as_that_point_everywhere():
    """
    Asserts that a drone reads an axis holding one point as that point at
    any coordinate along it, here the time and the height, while it still
    interpolates along an axis holding more.
    """
    field = linear(
        Time        = [30.0],
        height      = [5.0],
        south_north = [20.0],
        west_east   = [20.0, 60.0]
    )

    readings = Air.from_dataset(Dataset({"field": field})).sampled(
        numpy.array([[40.0, 900.0, 77.0]]),
        500.0
    )

    assert_allclose(readings["field"], [30.0 + 2 * 5.0 + 3 * 20.0 + 4 * 40.0])


def test_still_air_reads_no_excess_and_no_wind_anywhere():
    """
    Asserts that still air reads zero on every channel a flight samples at
    drones scattered across space and time.
    """
    readings = Air.still().sampled(
        numpy.array([[0.0, 0.0, 0.0], [-5e3, 9e3, 400.0]]),
        1e4
    )

    assert set(readings) == {"excess", "u", "v", "w"}
    assert all((reading == 0).all() for reading in readings.values())


@mark.parametrize(
    "drones",
    [param(0, id="no-drones"), param(1, id="one-drone"), param(4, id="four-drones")]
)
def test_sampling_reads_one_value_per_drone(air: Air, drones: int):
    """
    Asserts that each channel's reading holds one value per drone, no value
    where the flock holds no drone.
    """
    steps     = arange(drones, dtype=float)
    positions = numpy.stack([steps * 20, steps * 10, steps + 5], axis=1)

    readings = air.sampled(positions, 0.0)

    assert {name: reading.shape for name, reading in readings.items()} == {
        "linear"  : (drones,),
        "negated" : (drones,)
    }
