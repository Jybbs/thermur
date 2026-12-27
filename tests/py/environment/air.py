"""
Pins `Air`, meaning the grid it lays a dataset's channels out on, the values
it clips and the spacings it refuses, the readings `sampled` interpolates at
each drone's position and time, and the still air `Air.still` builds.
"""

from collections.abc import Callable
from dataclasses     import replace
from equinox         import filter_jit, tree_equal
from jax             import Array, enable_x64, numpy
from math            import nextafter
from numpy           import arange, finfo, inf
from numpy.testing   import assert_allclose
from pytest          import Subtests, fixture, mark, param, raises
from xarray          import DataArray, Dataset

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


@mark.parametrize(
    ("coordinates", "extent"),
    [
        param(
            {
                "Time"        : [30.0, 40.0],
                "height"      : [5.0, 10.0, 15.0],
                "south_north" : [20.0, 60.0],
                "west_east"   : [20.0, 60.0, 100.0]
            },
            ((0.0, 10.0), (5.0, 15.0), (20.0, 60.0), (20.0, 100.0)),
            id = "grid"
        ),
        param(
            {
                "Time"        : [30.0],
                "height"      : [5.0],
                "south_north" : [20.0],
                "west_east"   : [20.0, 60.0]
            },
            ((0.0, 0.0), (5.0, 5.0), (20.0, 20.0), (20.0, 60.0)),
            id = "one-point"
        ),
        param(
            {
                "Time"        : [40.0, 30.0],
                "height"      : [15.0, 10.0, 5.0],
                "south_north" : [60.0, 20.0],
                "west_east"   : [100.0, 60.0, 20.0]
            },
            ((-10.0, 0.0), (5.0, 15.0), (20.0, 60.0), (20.0, 100.0)),
            id = "descending"
        ),
        param(
            {
                "Time"   : ((arange(6) * 0.3 / 60).astype("float32") * 60).tolist(),
                "height" : [5.0],
                "south_north" : [20.0],
                "west_east"   : ((arange(4) + 0.5) * 39.9).tolist()
            },
            ((0.0, 1.5), (5.0, 5.0), (20.0, 20.0), (19.95, 139.65)),
            id = "rounded-spacing"
        ),
        param(
            {
                "Time"        : [1e9, 1e9 + 10.0],
                "height"      : [5.0],
                "south_north" : [20.0],
                "west_east"   : [20.0]
            },
            ((0.0, 10.0), (5.0, 5.0), (20.0, 20.0), (20.0, 20.0)),
            id = "snapshots-a-billion-seconds-in"
        )
    ]
)
def test_air_spans_its_grid_from_the_first_snapshot(
    coordinates : dict[str, list[float]],
    extent      : tuple[tuple[float, float], ...]
):
    """
    Asserts that the extent runs from the lowest to the highest point
    along each axis, the time counted from the first snapshot, that an
    axis holding one point spans that point alone, that points laid out in
    descending order span what they span in ascending order, and that the
    extent ends on the last point itself, at 1.5 s and 139.65 m, where the
    first spacing, of snapshots WRF times in single-precision minutes and of
    columns 39.9 m apart, steps out to a point short of it. Two snapshots a
    billion seconds into the simulation, which coincide in single precision
    until counted from the first, span the 10 s between them.
    """
    assert Air.from_dataset(Dataset({"field": linear(**coordinates)})).extent == extent


def placed_along(
    air      : Air,
    **points : tuple[float, ...]
) -> tuple[tuple[float, ...], ...]:
    """
    Lays out the points `air` holds along each axis, each axis `points`
    names holding the points given for it instead.
    """
    return tuple(
        points.get(axis, along) for axis, along in zip(
            Air.axes,
            air.points,
            strict = True
        )
    )


def taken_along(air: Air, **indices: list[int]) -> Array:
    """
    Keeps the points the channels of `air` hold at `indices` along each axis
    it names, in that order, and every point along the others.
    """
    channels = air.channels
    for axis, kept in indices.items():
        channels = channels.take(
            numpy.array(kept, dtype=int),
            axis = Air.axes.index(axis) + 1
        )
    return channels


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
    Asserts that each data variable becomes one channel in the order
    the dataset holds them, on the grid whose points along each axis the
    coordinates set.
    """
    assert air.names == ("linear", "negated")
    assert air.channels.shape == (2, 2, 3, 2, 3)
    assert air.channels.dtype == numpy.float32
    assert air.points == (
        (0.0, 10.0),
        (5.0, 10.0, 15.0),
        (20.0, 60.0),
        (20.0, 60.0, 100.0)
    )


@mark.parametrize(
    "positional",
    [
        param(0, id="by-keyword"),
        param(3, id="channels-last-and-names-by-position"),
        param(5, id="by-position")
    ]
)
def test_air_lays_its_points_out_from_each_first_point_spacing_and_last_point(
    air        : Air,
    positional : int
):
    """
    Asserts that air built from the first point, the spacing, and the last
    point along each axis holds the points the fixture's dataset places,
    evenly spaced from the first to the last, and reads the three back,
    whether `channels`, `last`, `names`, `origin`, and `spacing` are given
    by keyword, the first three by position, or all five by position.
    """
    grid = {
        "last"    : (10.0, 15.0, 60.0, 100.0),
        "origin"  : (0.0, 5.0, 20.0, 20.0),
        "spacing" : (10.0, 5.0, 40.0, 40.0)
    }
    arguments = list(
        {
            "channels" : air.channels,
            "last"     : grid["last"],
            "names"    : air.names,
            "origin"   : grid["origin"],
            "spacing"  : grid["spacing"]
        }.items()
    )

    built = Air(
        *(value for _, value in arguments[:positional]),
        **dict(arguments[positional:])
    )

    assert built.points == air.points
    assert {name: getattr(built, name) for name in grid} == grid


@mark.parametrize(
    "built",
    [
        param(
            lambda air: Air(air.channels, air.names, air.origin, air.spacing),
            id = "by-position"
        ),
        param(
            lambda air: Air(air.channels, air.names, air.origin, spacing=air.spacing),
            id = "spacing-by-keyword"
        ),
        param(
            lambda air: Air(
                channels = air.channels,
                names    = air.names,
                origin   = air.origin,
                spacing  = air.spacing
            ),
            id = "by-keyword"
        )
    ]
)
def test_air_spans_the_channels_from_the_origin_and_spacing(
    air   : Air,
    built : Callable[[Air], Air]
):
    """
    Asserts that the channel shape fixes the extent when only the origin and
    spacing are supplied, including a descending axis and one row.
    """
    grid = replace(
        air,
        channels = taken_along(air, south_north=[0]),
        points   = placed_along(
            air,
            height      = (15.0, 10.0, 5.0),
            south_north = (20.0,)
        )
    )

    assert tree_equal(built(grid), grid)


@mark.parametrize(
    "built",
    [
        param(
            lambda air: Air(air.channels, air.names, air.points),
            id = "names-and-points-by-position"
        ),
        param(
            lambda air: Air(air.channels, air.names, points=air.points),
            id = "names-by-position-points-by-keyword"
        ),
        param(
            lambda air: Air(
                air.channels,
                air.names,
                last    = air.last,
                origin  = air.origin,
                spacing = air.spacing
            ),
            id = "names-by-position-grid-by-keyword"
        )
    ]
)
def test_air_takes_its_names_then_its_points_by_position(
    air   : Air,
    built : Callable[[Air], Air]
):
    """
    Asserts that air given its names after its channels by position, then
    its points by position or by keyword, or each first point, spacing, and
    last point by keyword, holds the fixture's names and points.
    """
    rebuilt = built(air)

    assert rebuilt.names == air.names
    assert rebuilt.points == air.points


@mark.parametrize(
    ("built", "message"),
    [
        param(
            lambda air: Air(air.channels, air.names, air.points, air.last),
            r"at most \['names', 'points'\] after its channels",
            id = "past-the-names-and-points"
        ),
        param(
            lambda air: Air(
                air.channels,
                air.last,
                air.names,
                air.origin,
                air.spacing,
                air.points
            ),
            r"at most \['last', 'names', 'origin', 'spacing'\] after its channels",
            id = "past-the-grid"
        ),
        param(
            lambda air: Air(air.channels, air.names, names=air.names),
            r"\['names'\] both by position and by keyword",
            id = "names-twice"
        ),
        param(
            lambda air: Air(
                air.channels,
                air.last,
                air.names,
                air.origin,
                air.spacing,
                last = air.last
            ),
            r"\['last'\] both by position and by keyword",
            id = "last-twice"
        )
    ]
)
def test_air_refuses_a_value_given_by_position_twice_or_past_its_order(
    air     : Air,
    built   : Callable[[Air], Air],
    message : str
):
    """
    Asserts that air given more values by position than the order its first
    one sets holds, or given one value both by position and by keyword,
    is refused.
    """
    with raises(TypeError, match=message):
        built(air)


def test_air_lays_its_points_out_evenly_with_no_measured_points(air: Air):
    """
    Asserts that the points laid out from each first point, spacing, and
    last point the fixture holds, with no measured points given, are the
    points the fixture's dataset places.
    """
    assert (
        air.laid_out(last=air.last, origin=air.origin, spacing=air.spacing)
        == air.points
    )


@mark.parametrize(
    "given",
    [
        param({"points": ((0.0,), (0.0,), (0.0,), (0.0,))}, id="no-names"),
        param({"names": ("field",)}, id="no-points"),
        param(
            {"names": ("field",), "origin": (0.0, 0.0, 0.0, 0.0)},
            id = "a-first-point-alone"
        )
    ]
)
def test_air_refuses_construction_lacking_its_names_or_its_grid(
    given: dict[str, object]
):
    """
    Asserts that air built with no names, or with neither its points nor
    each first point, spacing, and last point, is refused.
    """
    with raises(TypeError, match="Air takes its names, and its points"):
        Air(numpy.zeros((1, 1, 1, 1, 1), dtype="float32"), **given)


@mark.parametrize(
    ("taken", "points", "extent"),
    [
        param(
            {"Time": [0, 1, 1, 1]},
            (
                tuple((arange(4) * 0.1).tolist()),
                (5.0, 10.0, 15.0),
                (20.0, 60.0),
                (20.0, 60.0, 100.0)
            ),
            ((0.0, 3 * 0.1), (5.0, 15.0), (20.0, 60.0), (20.0, 100.0)),
            id = "snapshots-a-tenth-of-a-second-apart"
        ),
        param(
            {},
            (
                (0.0, 10.0),
                (5.0, 10.0, 15.0),
                (20.0, 60.0),
                tuple(nextafter(column, -inf) for column in (20.0, 60.0, 100.0))
            ),
            (
                (0.0, 10.0),
                (5.0, 15.0),
                (20.0, 60.0),
                (nextafter(20.0, -inf), nextafter(100.0, -inf))
            ),
            id = "columns-one-double-step-west"
        ),
        param(
            {"height": [0]},
            ((0.0, 10.0), (10.0,), (20.0, 60.0), (20.0, 40.0, 60.0)),
            ((0.0, 10.0), (10.0, 10.0), (20.0, 60.0), (20.0, 60.0)),
            id = "one-height-at-10-and-columns-20-apart"
        )
    ]
)
def test_air_spans_a_grid_built_with_its_own_points(
    air    : Air,
    extent : tuple[tuple[float, float], ...],
    points : tuple[tuple[float, ...], ...],
    taken  : dict[str, list[int]]
):
    """
    Asserts that air built from new points beside the channels they hold
    spans those points, four snapshots 0.1 s apart spanning up to `3 * 0.1`
    s, each column moved one double-precision step west ending on the moved
    last column rather than the old one, and one height kept at 10 m beside
    columns 20 m apart spanning that height alone and the columns up to
    60 m.
    """
    replaced = replace(air, channels=taken_along(air, **taken), points=points)

    assert replaced.extent == extent


@mark.parametrize(
    ("taken", "changed", "refusal"),
    [
        param(
            {"south_north": [0]},
            {},
            r"other than one value per point along \['south_north'\]",
            id = "one-row-kept-beside-two"
        ),
        param(
            {},
            {"south_north": (20.0, 60.0, 100.0)},
            r"other than one value per point along \['south_north'\]",
            id = "a-third-row"
        ),
        param(
            {"Time": []},
            {},
            r"other than one value per point along \['Time'\]",
            id = "snapshots-emptied"
        ),
        param(
            {"south_north": [0]},
            {},
            r"along \['south_north'\] lies off the grid the channels hold",
            id = "one-row-kept-beside-two-off-the-grid"
        ),
        param(
            {"Time": []},
            {"Time": ()},
            r"holds no point along \['Time'\]",
            id = "no-snapshots"
        ),
        param(
            {},
            {"height": (5.0, 10.0, 20.0)},
            r"\['height'\] are unevenly spaced",
            id = "heights-unevenly-spaced"
        ),
        param(
            {},
            {"height": (50.0, 50.000001, 50.000002)},
            r"\['height'\] coincide in single precision",
            id = "heights-a-micrometer-apart"
        ),
        param(
            {"height": [0]},
            {"height": (float("nan"),)},
            r"\['height'\] must be finite",
            id = "missing-only-height"
        ),
        param(
            {},
            {"south_north": (20.0, inf)},
            r"\['south_north'\] must be finite",
            id = "unbounded-north"
        ),
        param(
            {},
            {"height": (0.0, 4e-9, 2e-9)},
            r"\['height'\] are unevenly spaced",
            id = "heights-reverse-direction"
        )
    ]
)
def test_air_refuses_a_grid_its_channels_and_points_disagree_on(
    air     : Air,
    changed : dict[str, tuple[float, ...]],
    refusal : str,
    taken   : dict[str, list[int]]
):
    """
    Asserts that air built from channels holding other than one value per
    point along an axis, as one row kept beside the two rows of the old grid
    or the two snapshots emptied beside their points, is refused, naming the
    axis, rather than spanning points it holds no value at, and that an axis
    holding no point, points unevenly spaced, or heights a micrometer apart,
    which coincide in single precision, is refused.
    """
    with raises(ValueError, match=refusal):
        replace(
            air,
            channels = taken_along(air, **taken),
            points   = placed_along(air, **changed)
        )


@mark.parametrize(
    ("changed", "taken", "axis"),
    [
        param(
            {"Time": (0.0, 2.0, 4.0, 6.0, 8.0, 10.0)},
            {},
            "Time",
            id = "snapshot-spacing"
        ),
        param(
            {"Time": tuple(arange(11.0).tolist())},
            {},
            "Time",
            id = "one-second-apart"
        ),
        param(
            {"west_east": (20.0, 40.0, 60.0, 80.0, 100.0)},
            {},
            "west_east",
            id = "columns"
        ),
        param({"height": (10.0, 15.0)}, {}, "height", id="first-height"),
        param({}, {"height": [0]}, "height", id="one-height-kept"),
        param({"height": (10.0, 15.0)}, {"height": [0]}, "height", id="height-at-10"),
        param(
            {"south_north": (1000.0, 60.0)},
            {"south_north": [0]},
            "south_north",
            id = "row-at-1000"
        ),
        param(
            {"Time": (0.0, 9.99999, 10.0)},
            {},
            "Time",
            id = "snapshots-a-millionth-closer"
        ),
        param(
            {"west_east": (20.0, 59.9999, 99.9998, 100.0)},
            {},
            "west_east",
            id = "columns-a-tenth-of-a-millimeter-closer"
        ),
        param(
            {"south_north": (nextafter(20.0, inf), 20.0)},
            {"south_north": [0]},
            "south_north",
            id = "row-one-step-north"
        )
    ]
)
def test_air_refuses_points_laid_out_to_the_old_last_point(
    air     : Air,
    axis    : str,
    changed : dict[str, tuple[float, ...]],
    taken   : dict[str, list[int]]
):
    """
    Asserts that air built from the points a new spacing, a new first point,
    or one point kept along an axis lays out up to the last point of the old
    grid is refused, naming the axis, rather than spanning the old grid's
    edge, as six snapshots 2 s apart, laid out to the old last snapshot,
    stand beside the channels' two. A spacing one part in a million short,
    and a lone row moved one double-precision step north of its last point,
    are refused as well.
    """
    with raises(ValueError, match=rf"along \['{axis}'\] lies off the grid"):
        replace(
            air,
            channels = taken_along(air, **taken),
            points   = placed_along(air, **changed)
        )


@mark.parametrize(
    ("changed", "thinned", "axis"),
    [
        param({"spacing": (2.0, 5.0, 40.0, 40.0)}, None, "Time", id="snapshot-spacing"),
        param({"spacing": (1.0, 5.0, 40.0, 40.0)}, None, "Time", id="one-second-apart"),
        param({"spacing": (10.0, 5.0, 40.0, 20.0)}, None, "west_east", id="columns"),
        param({"origin": (0.0, 10.0, 20.0, 20.0)}, None, "height", id="first-height"),
        param({}, "height", "height", id="one-height-kept"),
        param(
            {"origin": (0.0, 10.0, 20.0, 20.0)},
            "height",
            "height",
            id = "height-at-10"
        ),
        param(
            {"origin": (0.0, 5.0, 1000.0, 20.0)},
            "south_north",
            "south_north",
            id = "row-at-1000"
        ),
        param(
            {"spacing": (9.99999, 5.0, 40.0, 40.0)},
            None,
            "Time",
            id = "snapshots-a-millionth-closer"
        ),
        param(
            {"spacing": (10.0, 5.0, 40.0, 39.9999)},
            None,
            "west_east",
            id = "columns-a-tenth-of-a-millimeter-closer"
        ),
        param(
            {
                "last"   : (10.0, 15.0, 20.0, 100.0),
                "origin" : (0.0, 5.0, nextafter(20.0, inf), 20.0)
            },
            "south_north",
            "south_north",
            id = "row-one-step-north"
        )
    ]
)
def test_air_refuses_a_grid_its_last_point_is_off(
    air     : Air,
    axis    : str,
    changed : dict[str, tuple[float, float, float, float]],
    thinned : str | None
):
    """
    Asserts that air built from a grid with a new spacing, a new first
    point, or one point kept along an axis, beside the last point of the old
    grid, is refused, naming the axis, rather than spanning the old grid's
    edge, as snapshots 2 s apart would leave the extent ending on the old
    last snapshot at 10 s. A spacing one part in a million short, and a lone
    row moved one double-precision step north of its last point, are refused
    as well.
    """
    channels = taken_along(air, **{thinned: [0]}) if thinned else air.channels

    with raises(ValueError, match=rf"along \['{axis}'\] lies off the grid"):
        replace(air, channels=channels, **changed)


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


def test_air_spans_a_grid_built_with_its_own_last_point(air: Air):
    """
    Asserts that air built from a grid with one height kept at 10 m and
    columns 20 m apart, each beside the last point it places, spans that
    height alone and the columns up to 60 m.
    """
    replaced = replace(
        air,
        channels = taken_along(air, height=[0]),
        last     = (10.0, 10.0, 60.0, 60.0),
        origin   = (0.0, 10.0, 20.0, 20.0),
        spacing  = (10.0, 1.0, 40.0, 20.0)
    )

    assert replaced.extent == ((0.0, 10.0), (10.0, 10.0), (20.0, 60.0), (20.0, 60.0))


def test_air_spreads_a_variable_along_an_axis_it_lacks():
    """
    Asserts that a variable lacking one of the axes takes the same value
    along it, on the points the variable holding every axis places, and that
    an axis holding one point takes a spacing of one.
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

    assert air.points == ((0.0,), (5.0, 10.0), (20.0,), (20.0,))
    assert air.spacing == (1.0, 5.0, 1.0, 1.0)
    assert_allclose(air.channels[1, 0, :, 0, 0], [ground.item()] * 2)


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


def test_sampling_on_a_height_reads_that_height_alone_with_64_bit_mode_on():
    """
    Asserts that a drone at single precision on the lowest of heights 20 m
    apart from 20.2 m reads that height's value alone with 64-bit mode on,
    beside a height holding a billion, which any weight left on it would
    carry into the reading.
    """
    field = linear(
        Time        = [0.0],
        height      = [20.2, 40.2, 60.2],
        south_north = [20.0],
        west_east   = [20.0]
    ).copy(data=[[[[0.0]], [[1e9]], [[0.0]]]])

    with enable_x64(True):
        readings = Air.from_dataset(Dataset({"field": field})).sampled(
            numpy.array([[20.0, 20.0, 20.2]], dtype="float32"),
            0.0
        )

    assert readings["field"].tolist() == [0.0]


@mark.parametrize(
    ("heights", "height", "dtype"),
    [
        param([20.2, 40.2, 60.2], 40, "int32", id="whole-meters-between-heights"),
        param(
            [50.0, 50.01, 50.02],
            50.0,
            "float16",
            id = "half-precision-on-heights-a-centimeter-apart"
        )
    ]
)
def test_sampling_reads_positions_of_any_precision_between_the_points(
    dtype   : str,
    height  : float,
    heights : list[float]
):
    """
    Asserts that a drone at a height held in whole meters, between heights
    placed at fractions of a meter, or in half precision, on heights a
    centimeter apart, reads the linear field at its own height, the grid's
    points kept at least in single precision rather than rounded to the
    drone's.
    """
    field = linear(
        Time        = [0.0],
        height      = heights,
        south_north = [20.0],
        west_east   = [20.0]
    )

    readings = Air.from_dataset(Dataset({"field": field})).sampled(
        numpy.array([[20, 20, height]], dtype=dtype),
        0.0
    )

    assert_allclose(readings["field"], [2 * height + 3 * 20.0 + 4 * 20.0], rtol=1e-6)


@mark.parametrize(
    "built",
    [
        param(lambda air: Air.still(), id="still-air"),
        param(
            lambda air: Air.still().sampled(air.channels[0, 0, 0], 0.0),
            id = "sampled"
        ),
        param(lambda air: replace(air, channels=air.channels + 1), id="channels"),
        param(
            lambda air: replace(
                air,
                channels = taken_along(air, height=[0]),
                last     = (10.0, 10.0, 60.0, 60.0),
                origin   = (0.0, 10.0, 20.0, 20.0),
                spacing  = (10.0, 1.0, 40.0, 20.0)
            ),
            id = "grid"
        )
    ]
)
def test_air_is_built_under_jit_as_outside_it(air: Air, built: Callable[[Air], object]):
    """
    Asserts that still air, its readings, and air replaced with new channels
    or a new grid come out of `jit` as they do outside it, the grid's checks
    reading only its static points.
    """
    assert tree_equal(filter_jit(built)(air), built(air))


@mark.parametrize("snapshot", [param(1, id="second"), param(2, id="third")])
@mark.parametrize("dtype", ["float32", "float16", "int32"])
@mark.parametrize(
    "replaced",
    [
        param(lambda air: air, id="as-measured"),
        param(lambda air: replace(air, last=air.last), id="same-last-point"),
        param(lambda air: replace(air, origin=air.origin), id="same-first-point"),
        param(lambda air: replace(air, spacing=air.spacing), id="same-spacing"),
        param(
            lambda air: replace(
                air,
                last   = (*air.last[:2], 30.0, *air.last[3:]),
                origin = (*air.origin[:2], 30.0, *air.origin[3:])
            ),
            id = "row-moved-north"
        )
    ]
)
def test_sampling_on_a_snapshot_reads_that_snapshot_alone(
    dtype    : str,
    replaced : Callable[[Air], Air],
    snapshot : int
):
    """
    Asserts that a drone at the time of a snapshot reads that snapshot's
    value alone, on four snapshots WRF times 0.9 s apart in single
    precision, whose rounding drifts the gaps between them apart, beside a
    first snapshot holding a clipped infinity, which any weight left on it
    would carry into the reading. The drone reads it alike at a position
    held in single precision, half precision, or whole meters, the time kept
    in at least single precision, and on air whose first point, spacing, or
    last point is replaced with its own, or whose lone row is moved north,
    each keeping the measured snapshots.
    """
    times = (arange(4) * 0.9).astype("float32").tolist()
    field = linear(
        Time        = times,
        height      = [5.0],
        south_north = [20.0],
        west_east   = [20.0]
    ).copy(data=[[[[inf]]], [[[1.0]]], [[[2.0]]], [[[3.0]]]])
    readings = replaced(Air.from_dataset(Dataset({"field": field}))).sampled(
        numpy.array([[20, 20, 5]], dtype=dtype),
        times[snapshot]
    )

    assert readings["field"].tolist() == [float(snapshot)]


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


def test_sampling_reads_points_laid_out_in_descending_order_as_ascending():
    """
    Asserts that each channel read between the points of a grid laid out in
    descending order along the height, the rows, and the columns takes the
    value it takes on the same grid laid out in ascending order.
    """
    ascending = {
        "Time"        : [30.0, 40.0],
        "height"      : [5.0, 10.0, 15.0],
        "south_north" : [20.0, 60.0],
        "west_east"   : [20.0, 60.0, 100.0]
    }
    positions = numpy.array([[40.0, 30.0, 7.5], [90.0, 50.0, 12.0]])

    readings = [
        Air.from_dataset(Dataset({"field": linear(**coordinates)})).sampled(
            positions,
            4.0
        )["field"]
        for coordinates in (
            ascending,
            ascending
            | {axis: ascending[axis][::-1] for axis in Air.axes[1:]}
        )
    ]

    assert_allclose(readings[1], readings[0], rtol=1e-6)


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
