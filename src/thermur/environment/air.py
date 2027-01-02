"""
Holds `Air`, the channels of a WRF-SFIRE output laid out on a uniform
`(time, height, y, x)` grid, which a flight samples at each drone's position
inside `jit` and `vmap`. `WrfOutput.air` builds it, the `air` step reads it,
and `Air.still` builds the air of a flight through neither fire nor wind.
"""

from equinox           import Module, field
from functools         import partial
from jax               import Array, vmap
from jax.numpy         import arange, asarray, full_like, interp, result_type, zeros
from jax.scipy.ndimage import map_coordinates
from jax.typing        import ArrayLike
from numpy             import allclose, diff, dtype, finfo, fromiter, linspace
from typing            import ClassVar, Self
from xarray            import Dataset


class Air(Module):
    """
    The channels a flight reads, each on one uniform grid of snapshots,
    fixed heights above the ground, rows, and columns, whose points along
    each axis are static, so `jit` compiles one flight per grid.
    """

    axes: ClassVar[tuple[str, ...]] = ("Time", "height", "south_north", "west_east")
    """
    The dimensions the grid lays its points out along, in the order of the
    axes of `channels` after the first.
    """

    channels: Array
    """
    The value of every channel at every point of the grid, `(n_channels,
    n_times, n_heights, n_rows, n_columns)`.
    """

    names: tuple[str, ...] = field(static=True)
    """
    The name of each channel, in the order `channels` holds them.
    """

    points: tuple[tuple[float, ...], ...] = field(static=True)
    """
    The points the grid holds along each axis, as the dataset places them
    or as `__init__` lays them out from each axis's first point, spacing,
    and last point, in seconds since the simulation started and in meters
    above the ground, north of the southern edge, and east of the western
    edge.
    """

    def __check_init__(self):
        """
        Refuses a grid holding no point along an axis, a grid whose
        `channels` hold other than one value per point along an axis, a grid
        whose points along an axis are unevenly spaced, and a grid whose
        points along an axis, as `timed` counts them, coincide in the single
        precision a flight samples them in, so the edges `extent` reads are
        always the points the values stand on, and a drone on a point reads
        that point's value. The checks read only the static points and the
        shape of `channels`, so air is built alike inside `jit` and outside
        it.

        Raises:
            ValueError: Where an axis holds no point, where the channels
                        hold other than one value per point along it, where
                        its points are unevenly spaced, or where they are
                        nonfinite or coincide in single precision.
        """
        along = dict(zip(self.axes, self.points, strict=True))
        empty = [axis for axis, points in along.items() if not points]
        if empty:
            raise ValueError(f"The grid holds no point along {empty}")

        unmatched = [
            axis
            for (axis, points), held in zip(
                along.items(),
                self.channels.shape[1:],
                strict = True
            )
            if len(points) != held
        ]
        if unmatched:
            raise ValueError(
                f"The last point along {unmatched} lies off the grid the channels "
                f"hold, the channels holding other than one value per point along "
                f"{unmatched}"
            )

        limit     = float(finfo("float32").max)
        unbounded = [
            axis
            for axis, points in zip(self.axes, self.timed, strict=True)
            if not all(abs(point) <= limit for point in points)
        ]
        if unbounded:
            raise ValueError(
                f"The points along {unbounded} must be finite in single precision"
            )

        uneven = [
            axis
            for axis, points in along.items()
            if not allclose(step := diff(points), step[:1])
            or ((step < 0).any() and (step > 0).any())
        ]
        if uneven:
            raise ValueError(f"The points along {uneven} are unevenly spaced")

        coincident = [
            axis
            for axis, points in zip(self.axes, self.timed, strict=True)
            if (diff(fromiter(points, dtype="float32")) == 0).any()
        ]
        if coincident:
            raise ValueError(
                f"The points along {coincident} coincide in single precision"
            )

    def __init__(
        self,
        channels : Array,
        *placed  : tuple[str, ...] | tuple[float, ...] | tuple[tuple[float, ...], ...],
        last     : tuple[float, ...] | None             = None,
        names    : tuple[str, ...] | None               = None,
        origin   : tuple[float, ...] | None             = None,
        points   : tuple[tuple[float, ...], ...] | None = None,
        spacing  : tuple[float, ...] | None             = None
    ):
        """
        Lays the grid out on `points`, or, where `origin`, `spacing`, or
        `last` is given, on points evenly spaced from each axis's first
        point to its last, with `points` supplying each of the three not
        given, so a replacement naming a new first point, spacing, or
        last point lays out a new grid along each axis it moves. With only
        `origin` and `spacing`, the channel shape sets the last point.
        Each argument is taken by keyword or by position in the order
        `positional` reads off the first of `placed`.

        Raises:
            TypeError: Where more values are given by position than that
                       order holds, where one is given both by position
                       and by keyword, where `names` is not given, or where
                       neither `points` nor both `origin` and `spacing`
                       are given.
            ValueError: Where the last point along an axis differs in any
                        bit from the one the first point and the spacing
                        reach across the channels' points along it.
        """
        order = self.positional(placed)
        given = {
            "last"    : last,
            "names"   : names,
            "origin"  : origin,
            "points"  : points,
            "spacing" : spacing
        }
        if len(placed) > len(order):
            raise TypeError(
                f"Air takes at most {list(order)} after its channels by position"
            )

        doubled = [name for name in order[: len(placed)] if given[name] is not None]
        if doubled:
            raise TypeError(f"Air takes {doubled} both by position and by keyword")

        given |= dict(zip(order, placed, strict=False))
        laid   = (given["origin"], given["spacing"], given["last"])
        if given["names"] is None or (given["points"] is None and None in laid[:2]):
            raise TypeError(
                "Air takes its names, and its points or each first point and spacing"
            )

        self.channels = channels
        self.names    = given["names"]
        if given["points"] is None and given["last"] is None:
            self.points = tuple(
                tuple(start + index * step for index in range(count))
                for start, step, count in zip(
                    given["origin"],
                    given["spacing"],
                    channels.shape[1:],
                    strict = True
                )
            )
            return

        if given["points"] is not None:
            self.points = given["points"]

        if laid != (None, None, None):
            self.points = self.laid_out(
                last     = self.last if given["last"] is None else given["last"],
                measured = given["points"],
                origin   = self.origin if given["origin"] is None else given["origin"],
                spacing  =
                    self.spacing if given["spacing"] is None else given["spacing"]
            )

    @property
    def extent(self) -> tuple[tuple[float, float], ...]:
        """
        Lays out the lowest and the highest point the grid holds along
        each axis, whichever of the two the axis starts on, from the points
        `timed` counts. An axis holding one point spans that point alone,
        though `sampled` reads the point everywhere along it.
        """
        return tuple(tuple(sorted((points[0], points[-1]))) for points in self.timed)

    @property
    def last(self) -> tuple[float, ...]:
        """
        Lays out the last point along each axis, in the unit of `origin`
        along it.
        """
        return tuple(points[-1] for points in self.points)

    @property
    def origin(self) -> tuple[float, ...]:
        """
        Lays out the first point along each axis, in seconds since the
        simulation started and in meters above the ground, north of the
        southern edge, and east of the western edge.
        """
        return tuple(points[0] for points in self.points)

    @property
    def spacing(self) -> tuple[float, ...]:
        """
        Lays out the distance `spaced` divides out of the first and the last
        point along each axis, in the unit of `origin` along it.
        """
        return tuple(
            self.spaced(end=points[-1], points=len(points), start=points[0])
            for points in self.points
        )

    @property
    def timed(self) -> tuple[tuple[float, ...], ...]:
        """
        Lays out the points along each axis with the times counted from the
        first snapshot, as `sampled` counts them.
        """
        first, *rest = self.points
        return (tuple(point - first[0] for point in first), *rest)

    @classmethod
    def from_dataset(cls, channels: Dataset) -> Self:
        """
        Lays out each data variable of `channels` as one channel, on the
        dimensions `axes` names and the points the dataset places along
        each, a variable lacking one of them taking the same value along it.

        An infinite value becomes half the largest finite single-precision
        value, keeping its sign, so a reading stays finite, since the
        weighted sum `map_coordinates` takes of values at the largest one
        rounds past it to infinity.

        Raises:
            ValueError: Where the points along an axis are unevenly spaced.
        """
        stacked = channels.to_dataarray("channel").transpose("channel", *cls.axes)
        bound   = finfo("float32").max / 2
        return cls(
            channels = asarray(stacked.values.clip(-bound, bound), dtype="float32"),
            names    = tuple(channels.data_vars),
            points   = tuple(
                tuple(map(float, stacked[axis].values)) for axis in cls.axes
            )
        )

    @staticmethod
    def indexed(coordinates: Array, points: tuple[float, ...]) -> Array:
        """
        Places each of `coordinates` along an axis holding `points` at its
        fractional index among them, through `jax.numpy.interp`, which gives
        a coordinate on a point that point's index exactly, a coordinate
        between two points the share of the way across the gap, and a
        coordinate past either end the index of the nearer end. The points
        are handed over lowest first, whichever end the axis starts on,
        and in the precision of `coordinates` raised to at least single
        precision, so a coordinate on a point stays on it with 64-bit mode
        on, and whole-number or half-precision coordinates leave the points
        unrounded.
        """
        order = slice(None, None, 1 if points[-1] >= points[0] else -1)
        return interp(
            coordinates,
            asarray(points[order], dtype=Air.precision(coordinates)),
            arange(len(points))[order]
        )

    def laid_out(
        self,
        *,
        last     : tuple[float, ...],
        origin   : tuple[float, ...],
        spacing  : tuple[float, ...],
        measured : tuple[tuple[float, ...], ...] | None = None
    ) -> tuple[tuple[float, ...], ...]:
        """
        Lays out the points along each axis evenly from its first point in
        `origin` to its last point in `last`, one per value `channels` holds
        along it, as `spread` places them, so an axis whose first point,
        last point, and count of points match its `measured` points keeps
        those points, and with no `measured` points every axis is spread
        anew.

        Raises:
            ValueError: Where the spacing along an axis differs in any
                        bit from the one `spaced` divides out of its first
                        and last point, or where an axis holding one point
                        starts and ends on different points.
        """
        held = self.channels.shape[1:]
        off  = [
            axis
            for axis, start, end, step, count in zip(
                self.axes,
                origin,
                last,
                spacing,
                held,
                strict = True
            )
            if step != self.spaced(end=end, points=count, start=start)
            or (count == 1 and end != start)
        ]
        if off:
            raise ValueError(f"The last point along {off} lies off the grid")

        return tuple(
            self.spread(
                count    = count,
                end      = end,
                measured = along,
                start    = start
            )
            for along, start, end, count in zip(
                measured or ((),) * len(self.axes),
                origin,
                last,
                held,
                strict = True
            )
        )

    @staticmethod
    def positional(placed: tuple[object, ...]) -> tuple[str, ...]:
        """
        Orders the values `__init__` takes after `channels` by position,
        with `names` first where the first tuple holds strings. A tuple
        of numbers after the names gives the origin, and a tuple of tuples
        gives all the points. A tuple of numbers before the names gives the
        last point.
        """
        if all(isinstance(name, str) for name in next(iter(placed), ())):
            if len(placed) > 1 and placed[1] and not isinstance(placed[1][0], tuple):
                return ("names", "origin", "spacing")

            return ("names", "points")

        return ("last", "names", "origin", "spacing")

    @staticmethod
    def precision(coordinates: ArrayLike) -> dtype:
        """
        Gives the precision `sampled` reads a coordinate and the points
        of the grid in, the precision of `coordinates` raised to at least
        single precision, so whole-number or half-precision positions leave
        the points and the times unrounded, and 64-bit positions keep 64
        bits where JAX's 64-bit mode is on.
        """
        return result_type(coordinates, "float32")

    def sampled(self, positions: Array, t: ArrayLike) -> dict[str, Array]:
        """
        Reads every channel at each drone's position at the time `t` after
        the first snapshot, through one `map_coordinates` call per channel
        under `vmap`, which interpolates linearly between the grid's points
        and holds the value at the grid's edge beyond it. A drone on a point
        the grid holds reads the value at that point alone.

        Args:
            positions: Each drone's east, north, and height above the
                       ground, in meters, `(n_drones, 3)`.
            t: The time, in seconds since the grid's first snapshot, which
               a flight counts from its own start, read in the precision of
               `positions` raised to at least single precision.

        Returns:
            Each channel's reading at each drone, `(n_drones,)`, by the
            channel's name.
        """
        x, y, z = positions.T
        indices = [
            self.indexed(coordinates, points)
            for coordinates, points in zip(
                (full_like(x, t, dtype=self.precision(x)), z, y, x),
                self.timed,
                strict = True
            )
        ]
        readings = vmap(
            partial(map_coordinates, coordinates=indices, mode="nearest", order=1)
        )(
            self.channels
        )
        return dict(zip(self.names, readings, strict=True))

    @staticmethod
    def spaced(*, end: float, points: int, start: float) -> float:
        """
        Divides the distance from the first point `start` to the last point
        `end` along an axis evenly among the gaps between its `points`,
        and gives an axis holding one point a spacing of one, which
        `mode="nearest"` reads as that point everywhere along the axis.
        """
        return (end - start) / (points - 1) if points > 1 else 1.0

    @staticmethod
    def spread(
        *,
        count    : int,
        end      : float,
        measured : tuple[float, ...],
        start    : float
    ) -> tuple[float, ...]:
        """
        Lays out `count` points along an axis evenly from `start` to `end`
        through `numpy.linspace`, which ends the axis on `end` itself, or
        keeps the `measured` points where they already start on `start`, end
        on `end`, and number `count`.
        """
        if (measured[:1], measured[-1:], len(measured)) == ((start,), (end,), count):
            return measured

        return tuple(linspace(start, end, count).tolist())

    @classmethod
    def still(cls) -> Self:
        """
        Builds air holding no excess temperature and no wind, one point
        along each axis, which `mode="nearest"` reads at every position
        and time.
        """
        return cls(
            channels = zeros((4, 1, 1, 1, 1), dtype="float32"),
            names    = ("excess", "u", "v", "w"),
            points   = ((0.0,), (0.0,), (0.0,), (0.0,))
        )
