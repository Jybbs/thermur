"""
Holds `Air`, the channels of a WRF-SFIRE output laid out on a uniform
`(time, height, y, x)` grid, which a flight samples at each drone's position
inside `jit` and `vmap`. `WrfOutput.air` builds it, the `air` step reads it,
and `Air.still` builds the air of a flight through neither fire nor wind.
"""

from equinox           import Module, field
from functools         import partial
from jax               import Array, vmap
from jax.numpy         import arange, asarray, full_like, interp, zeros
from jax.scipy.ndimage import map_coordinates
from jax.typing        import ArrayLike
from numpy             import allclose, diff, finfo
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
    The points the grid holds along each axis as the dataset places them,
    in seconds since the simulation started and in meters above the
    ground, north of the southern edge, and east of the western edge.
    """

    def __check_init__(self):
        """
        Refuses a grid holding no point along an axis, a grid whose
        `channels` hold other than one value per point along an axis, a grid
        whose points along an axis are unevenly spaced, and a grid whose
        points along an axis, as `timed` counts them, coincide in the single
        precision a flight samples them in, so the edges `extent` reads are
        always the points the values stand on, and a drone on a point reads
        that point's value.

        Raises:
            ValueError: Where an axis holds no point, where the channels
                        hold other than one value per point along it, where
                        its points are unevenly spaced, or where two of them
                        coincide in single precision.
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
                f"The channels hold other than one value per point along {unmatched}"
            )

        uneven = [
            axis
            for axis, points in along.items()
            if not allclose(step := diff(points), step[:1])
        ]
        if uneven:
            raise ValueError(f"The points along {uneven} are unevenly spaced")

        coincident = [
            axis
            for axis, points in zip(self.axes, self.timed, strict=True)
            if (diff(asarray(points, dtype="float32")) == 0).any()
        ]
        if coincident:
            raise ValueError(
                f"The points along {coincident} coincide in single precision"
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
        are handed over lowest first, whichever end the axis starts on, and
        in the precision of `coordinates`, so a coordinate on a point stays
        on it with 64-bit mode on.
        """
        order = slice(None, None, 1 if points[-1] >= points[0] else -1)
        return interp(
            coordinates,
            asarray(points[order], dtype=coordinates.dtype),
            arange(len(points))[order]
        )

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
            t: The time, in seconds since the grid's first snapshot, which a
               flight counts from its own start.

        Returns:
            Each channel's reading at each drone, `(n_drones,)`, by the
            channel's name.
        """
        x, y, z = positions.T
        indices = [
            self.indexed(coordinates, points)
            for coordinates, points in zip(
                (full_like(x, t), z, y, x),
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
