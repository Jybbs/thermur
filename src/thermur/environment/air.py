"""
Holds `Air`, the channels of a WRF-SFIRE output laid out on a uniform
`(time, height, y, x)` grid, which a flight samples at each drone's position
inside `jit` and `vmap`. `WrfOutput.air` builds it, the `air` step reads it,
and `Air.still` builds the air of a flight through neither fire nor wind.
"""

from equinox   import Module, field
from functools import partial
from jax       import Array, vmap
from jax.numpy import (
    asarray,
    ceil,
    clip,
    floor,
    full_like,
    ix_,
    moveaxis,
    ones_like,
    result_type,
    stack,
    where,
    zeros
)
from jax.scipy.ndimage import map_coordinates
from jax.typing        import ArrayLike
from numpy             import allclose, diff, finfo
from typing            import ClassVar, Self
from xarray            import Dataset


class Air(Module):
    """
    The channels a flight reads, each on one uniform grid of snapshots,
    fixed heights above the ground, rows, and columns, whose first point
    and spacing along each axis are static, so `jit` compiles one flight
    per grid.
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

    origin: tuple[float, float, float, float] = field(static=True)
    """
    The grid's first point along each axis, in seconds since the simulation
    started and in meters above the ground, north of the southern edge, and
    east of the western edge.
    """

    spacing: tuple[float, float, float, float] = field(static=True)
    """
    The distance between neighboring points along each axis, in the unit of
    `origin` along it.
    """

    @classmethod
    def from_dataset(cls, channels: Dataset) -> Self:
        """
        Lays out each data variable of `channels` as one channel, on the
        dimensions `axes` names, a variable lacking one of them taking the
        same value along it.

        An infinite value becomes half the largest finite single-precision
        value, keeping its sign, so a reading stays finite, since the
        weighted sum `map_coordinates` takes of values at the largest
        one rounds past it to infinity. An axis holding one point takes
        a spacing of one, which `mode="nearest"` reads as that point
        everywhere along the axis.

        Raises:
            ValueError: Where the points along an axis are unevenly spaced.
        """
        stacked = channels.to_dataarray("channel").transpose("channel", *cls.axes)
        steps   = {axis: diff(stacked[axis].values) for axis in cls.axes}
        uneven  = [axis for axis, step in steps.items() if not allclose(step, step[:1])]
        if uneven:
            raise ValueError(f"The points along {uneven} are unevenly spaced")

        bound = finfo("float32").max / 2
        return cls(
            channels = asarray(stacked.values.clip(-bound, bound), dtype="float32"),
            names    = tuple(channels.data_vars),
            origin   = tuple(float(stacked[axis][0]) for axis in cls.axes),
            spacing  = tuple(
                float(step[0]) if step.size else 1.0 for step in steps.values()
            )
        )

    def indices(self, positions: Array, t: ArrayLike) -> tuple[Array, ...]:
        """
        Maps each drone's position and time since the first snapshot to
        fractional grid indices, in the order of `axes`.
        """
        x, y, z = positions.T
        times   = full_like(x, t, dtype=result_type(x, t, self.channels))
        return tuple(
            (point - start) / step
            for point, start, step in zip(
                (times, z, y, x),
                (0.0, *self.origin[1:]),
                self.spacing,
                strict = True
            )
        )

    def rates(self, ground: Array, positions: Array, t: ArrayLike) -> dict[str, Array]:
        """
        Differentiates each interpolated reading along the drone's ground
        velocity and through time. At a grid plane the slope comes from the
        cell the drone enters, with the edge value held outside.

        Taking differences at the corners before interpolating the slopes
        keeps uniform air at zero rate and avoids rounding the two faces
        separately when motion cancels a change over time. Interpolating
        the magnitudes alongside the differences accounts for cancellation
        within a slope as well as between axes.
        """
        points          = stack(self.indices(positions, t), axis=-1)
        dtype           = result_type(points, ground, self.channels)
        points          = points.astype(dtype)
        east, north, up = ground.astype(dtype).T
        motion          = stack((ones_like(up), up, north, east), axis=-1) / asarray(
            self.spacing,
            dtype = dtype
        )

        def along(direction: Array, point: Array) -> Array:
            """
            Reads the corners of one cell and sums each axis's directional
            contribution from its interpolated corner differences.
            """
            lower = where(direction < 0, ceil(point) - 1, floor(point))
            ends  = clip(
                lower.astype("int32")[:, None] + asarray([0, 1]),
                0,
                asarray(self.channels.shape[1:])[:, None] - 1
            )
            corners   = self.channels[:, *ix_(*ends)].astype(dtype)
            fractions = point - lower

            def slope(axis: int) -> Array:
                """
                Interpolates the corner differences along `axis` and their
                magnitudes over the remaining axes at `fractions`.
                """
                edge   = moveaxis(corners, axis + 1, 1)
                change = edge[:, 1] - edge[:, 0]
                values = stack((change, abs(change)))
                for other in range(len(self.axes)):
                    if other != axis:
                        low, high = values[:, :, 0], values[:, :, 1]
                        weight    = fractions[other]
                        values    = (1 - weight) * low + weight * high

                return values

            slopes = stack([slope(axis) for axis in range(len(self.axes))])
            total  = (direction[:, None] * slopes[:, 0]).sum(0)
            scale  = (abs(direction[:, None]) * slopes[:, 1]).sum(0)
            return where(abs(total) > finfo(dtype).resolution * scale, total, 0.0)

        return dict(zip(self.names, vmap(along)(motion, points).T, strict=True))

    def sampled(self, positions: Array, t: ArrayLike) -> dict[str, Array]:
        """
        Reads every channel at each drone's position at the time `t` after
        the first snapshot, through one `map_coordinates` call per channel
        under `vmap`, which interpolates linearly between the grid's points
        and holds the value at the grid's edge beyond it.

        Args:
            positions: Each drone's east, north, and height above the
                       ground, in meters, `(n_drones, 3)`.
            t: The time, in seconds since the grid's first snapshot, which a
               flight counts from its own start.

        Returns:
            Each channel's reading at each drone, `(n_drones,)`, by the
            channel's name.
        """
        indices  = self.indices(positions, t)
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
            origin   = (0.0, 0.0, 0.0, 0.0),
            spacing  = (1.0, 1.0, 1.0, 1.0)
        )
