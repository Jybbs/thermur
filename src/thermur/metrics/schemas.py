"""
Holds `Plan`, the flock's size, its launch, and the length, the step, and
the seeds of one flight, which the settings nest as `plan`.
"""

from collections.abc import Mapping
from jax             import Array
from jax.numpy  import (
    argsort, array, cbrt, concatenate, cos, cumsum, deg2rad, finfo, interp, linalg,
    linspace, maximum, minimum, pi, sin, stack, tril, where, zeros, zeros_like
)
from jax.random import normal, split
from math       import gamma, prod, radians
from numpy      import arange, ndarray
from pydantic   import BaseModel, Field, model_validator
from typing     import Annotated, Self

from thermur.controller.components import Home
from thermur.controller.schemas    import Flock, unit
from thermur.environment.schemas   import Count, NonNegative, Positive


class Plan(BaseModel, extra="forbid", frozen=True, use_attribute_docstrings=True):
    """
    One flight, flown from one launch per seed, every draw deriving from
    `seed`.
    """

    airspeeds_m_s: tuple[Positive, Positive] = (6.9, 15.2)
    """
    The slowest and the fastest speed at which a drone's speed stays stable
    under one step of the integrator, in meters per second, the range the
    centers of starling flocks fly at.
    """

    axes: tuple[Positive, Positive, Positive] = (5.6, 2.8, 1.0)
    """
    The launch cloud's length, width, and depth, in proportion, the thin
    horizontal shape measured on starling flocks, whose long axis holds no
    fixed bearing to their motion, launched with its long axis along the
    course and its thin axis vertical.
    """

    center_m: tuple[float, float, float] = (1000.0, 1000.0, 150.0)
    """
    The center of the launch cloud, east, north, and above the ground, in
    meters, by default on the parametric threat's course to the front it
    crosses within two minutes, its height the lowest the launch's center
    takes, which `clearance_sd` raises for a deeper cloud.
    """

    clearance_sd: Positive = 4.0
    """
    The vertical standard deviations of the Gaussian reference cloud the
    launch's center sits at least above the ground, by default 4, which
    clears the uniform launch's lowest drone at every flock size at the
    default `density_per_m3` of 0.8 and `starling_m` of 0.69, where its
    vertical semi-axis reaches 2.47 of those deviations.
    """

    course_deg: float = 180.0
    """
    The launch heading in degrees counterclockwise from east, by default west.
    """

    cruise_m_s: Positive = 10.0
    """
    The speed each drone launches and cruises at, in meters per second.
    """

    density_per_m3: Positive = 0.8
    """
    The number of birds per cubic meter of the starling flock the uniform
    launch takes its spacing from, by default that of the flock of 781 birds
    in Table 1 of Ballerini and others' 2008 study in Animal Behaviour.
    """

    drones: Count = 1000
    """
    The size of the flock, by default near the median of the ten starling
    flocks of 448 to 2,631 birds the topological interaction was measured on.
    """

    duration_s: Positive = 120.0
    """
    The length of the flight, in seconds.
    """

    exclusion_m: NonNegative = 0.38
    """
    The distance a starling keeps from its neighbors, in meters, the hard
    core measured on the same study's flocks. No two drones of a uniform
    launch start nearer than this scaled by `similarity`, unless too few
    candidates stand that far apart.
    """

    frame_every: Count = 25
    """
    The number of steps between two kept frames.
    """

    neighbors: Count = 7
    """
    The number of topological neighbors each drone senses.
    """

    reach_m: Positive | None = Field(
        default_factory  = lambda data: Home().turning_m(data["cruise_m_s"]),
        validate_default = True
    )
    """
    The horizontal distance from `center_m` the launch draw is clipped to,
    in meters, by default the settings' roost disk's radius less twice the
    cruise speed squared over the disk's bound, the distance a drone takes
    to turn, which keeps the plant's lag inside the disk.
    """

    resolution_s: Positive = 0.005
    """
    The time resolution of the Brownian path, in seconds, which a flight at
    a smaller `step_s` replays unchanged.
    """

    scatter_deg: Annotated[float, Field(ge=0, lt=90)] = 10.0
    """
    The spread of the launch headings about the course, in degrees.
    """

    seed: int = 0
    """
    The value every draw of a flight derives from.
    """

    seeds: Count = 4
    """
    The number of launches flown together under `vmap`.
    """

    settled_s: NonNegative = 20.0
    """
    The start of the flight a statistic leaves out, in seconds.
    """

    shape_every_s: Positive = 1.0
    """
    The time between the frames a flight's shape is averaged over, in
    seconds, by default the second between the measurements a study of the
    starling model averages a flock's shape over.
    """

    spacing_m: Positive = 15.0
    """
    The cube root of the volume per drone of the Gaussian reference cloud,
    whose ellipsoid at one standard deviation holds it, in meters, which
    the starling scale and the launch's height read and the uniform
    launch's spacing scales in proportion to.
    """

    sparseness_m: tuple[Positive, Positive] = (0.63, 0.78)
    """
    The mean distance from a starling to its nearest neighbor at the border
    and at the center of its flock, in meters, read off Figure 6a of the
    same study for the flock of 781 birds. A uniform launch's density falls
    from the border inward as the inverse cube of this distance, running
    linearly between the two.
    """

    starling_m: Positive = 0.69
    """
    The nearest-neighbor distance of the starling flock the controller's
    values are taken at, in meters, by default that of the starling model's
    flock of 781 birds.
    """

    step_s: Positive = 0.02
    """
    The step of the integrator, in seconds.
    """

    stretch: Annotated[float, Field(ge=1)] = 1.75
    """
    The length of the region a drone of a uniform launch holds clear along
    the course over its length across it and up. A value above 1 leaves
    fewer nearest neighbors ahead and astern than abeam. The default leaves
    about 0.7 of an even share ahead and astern and 1.1 abeam, as Figure 2a
    of Ballerini and others' 2008 study in the Proceedings of the National
    Academy of Sciences maps them.
    """

    turn_at_s: NonNegative = 25.0
    """
    The moment the initiating flank starts the turn, in seconds.
    """

    turn_deg: float = 0.0
    """
    The angle the initiating flank banks inward through and then holds, in
    degrees counterclockwise, none by default.
    """

    turn_fraction: Annotated[float, Field(gt=0, le=0.5)] = 0.08
    """
    The share of drones on the outer flank initiating a turn, banking
    inward across the flock.
    """

    turn_ramp_s: NonNegative = 0.35
    """
    The time over which the initiating flank banks through `turn_deg`, in
    seconds, at a starling's scale, scaled by `similarity` in flight.
    """

    turning_deg_s: Positive = 2.0
    """
    The rotation of the flock's mean heading, over `turning_window_s`, past
    which a spontaneous turn counts as started, in degrees per second.
    """

    turning_window_s: Positive = 5.0
    """
    The time over which the flock's mean heading or a drone's heading is read
    for a turn, in seconds, longer than a step's noise on either.
    """

    uniform: bool = False
    """
    Whether the flock launches inside a bounded ellipsoid at a starling
    flock's scaled density, denser at its border, with a least distance
    between drones, rather than from the Gaussian reference cloud.
    """

    @property
    def depth_m(self) -> float:
        """
        Computes the reference cloud's vertical standard deviation, in
        meters, the thin axis of `axes` scaled to hold `spacing_m` cubed for
        each drone.
        """
        return (
            self.axes[2]
            * self.spacing_m
            * (3 * self.drones / (4 * pi * prod(self.axes))) ** (1 / 3)
        )

    @property
    def frame_s(self) -> float:
        """
        Multiplies the integrator's step by the steps between two frames.
        """
        return self.frame_every * self.step_s

    @property
    def frames(self) -> int:
        """
        Counts the frames a flight keeps.
        """
        return self.steps // self.frame_every

    @property
    def height_m(self) -> float:
        """
        Raises the launch's center to `clearance_sd` times `depth_m` where
        that clears `center_m`'s height, in meters, which leaves a flock of
        up to 1,026 drones at the default 150 m and lifts one of 2,000 to
        187 m.
        """
        return max(self.center_m[2], self.clearance_sd * self.depth_m)

    @property
    def launch_m(self) -> float:
        """
        Computes the nominal spacing of the uniform launch in meters, the
        cube root of the volume per bird at `density_per_m3` scaled by
        `similarity`, the same at every flock size.
        """
        return self.similarity * self.density_per_m3 ** (-1 / 3)

    @property
    def nearest_m(self) -> float:
        """
        Computes the mean distance from a drone of the reference cloud to
        its nearest neighbor, in meters, as that cloud's density sets it.

        Points scattered at random at a density `n` lie a mean `gamma(4 /
        3) * (4 * pi * n / 3) ** (-1 / 3)` from their nearest neighbor, and
        averaging that over a Gaussian cloud's drones, each at the density
        the cloud holds where it sits, leaves `spacing_m` times a constant
        of about 1.58 whatever the flock's size or `axes`.
        """
        return (
            gamma(4 / 3)
            * (3 / (4 * pi)) ** (2 / 3)
            * (3 * pi) ** (3 / 2)
            / (2 * pi)
            * self.spacing_m
        )

    @property
    def shape_frames(self) -> ndarray:
        """
        Indexes the settled frames `shape_every_s` apart, back from the
        last, every frame where `shape_every_s` is shorter than `frame_s`.
        """
        step = max(self.framed(self.shape_every_s), 1)
        return arange(self.frames - 1, self.framed(self.settled_s) - 1, -step)[::-1]

    @property
    def similarity(self) -> float:
        """
        Divides the reference cloud's `nearest_m` by `starling_m`, the
        factor by which the controller scales a starling flock at the same
        speed.
        """
        return self.nearest_m / self.starling_m

    @property
    def steps(self) -> int:
        """
        Counts the steps of the integrator.
        """
        return round(self.duration_s / self.step_s)

    @property
    def times(self) -> ndarray:
        """
        Lays out the time of each kept frame, at the end of its steps, in
        seconds.
        """
        return self.frame_s * arange(1, self.frames + 1)

    @property
    def turn_initiators(self) -> int:
        """
        Counts the drones on the initiating flank, at least one and at most
        half the flock.
        """
        return min(max(1, round(self.turn_fraction * self.drones)), self.drones // 2)

    @property
    def turn_rad(self) -> float:
        """
        Converts the initiating flank's turn into radians.
        """
        return radians(self.turn_deg)

    @property
    def turned(self) -> Array:
        """
        Computes the velocity the first drone holds through its turn, in
        meters per second.
        """
        return self.cruise_m_s * horizontal(self.course_deg + self.turn_deg)

    @property
    def turning_rad_s(self) -> float:
        """
        Converts the rotation rate a spontaneous turn starts past into
        radians per second.
        """
        return radians(self.turning_deg_s)

    @property
    def window(self) -> int:
        """
        Counts the kept frames in `turning_window_s`, at least one.
        """
        return max(self.framed(self.turning_window_s), 1)

    def borne(self, key: Array, semiaxes: Array) -> Array:
        """
        Places each drone of a uniform launch inside the unit ball, whose
        axes run along the course, across it, and up, and which `semiaxes`
        stretches to meters.

        The draw takes twice as many candidates as drones. Each is the
        first three of five Gaussian draws over the length of all five, a
        point uniform on the sphere in five dimensions, whose projection
        onto three falls uniformly inside the unit ball. Each candidate's
        radius then moves so that the density follows `sparseness_m` from
        the border inward. A candidate is passed over where any earlier
        one lies within `exclusion_m` scaled by `similarity`, that distance
        lengthened by `stretch` along the course. The first candidates left
        are the drones, filled out in the order drawn where too few are
        left.
        """
        drawn          = unit(normal(key, (2 * self.drones, 5)))[:, :3]
        radii          = linalg.norm(drawn, axis=1, keepdims=True)
        border, center = self.sparseness_m
        shells         = linspace(0.0, 1.0, 257)
        density        = shells**2 / (center - (center - border) * shells) ** 3
        held           = concatenate([zeros(1), cumsum(density[1:] + density[:-1])])
        moved          = interp(radii**3, held / held[-1], shells)
        points         = drawn * moved / maximum(radii, finfo(radii.dtype).tiny)
        scaled         = points * semiaxes / array([self.stretch, 1.0, 1.0])
        gaps           = linalg.norm(scaled[:, None] - scaled, axis=-1)
        return points[argsort(
            tril(gaps < self.similarity * self.exclusion_m, k=-1).any(axis=1),
            stable = True
        )[:self.drones]]

    def changed(self, **changes: object) -> Self:
        """
        Builds the plan carrying `changes`, validated as a plan built from
        scratch is, where `model_copy` validates nothing, refilling the
        `reach_m` the plan filled from its cruise speed where `changes`
        sets a cruise speed and no `reach_m`, and keeping a `reach_m` it
        was given.
        """
        kept = self.model_dump(exclude_unset=True) | changes
        if "reach_m" in kept or "cruise_m_s" in changes:
            return self.model_validate(kept)

        # Keep the reach the settings filled for this speed under a custom disk.
        plan = self.model_validate(kept | {"reach_m": self.reach_m})
        plan.model_fields_set.remove("reach_m")
        return plan

    def framed(self, seconds: float) -> int:
        """
        Counts the kept frames in `seconds`, to the nearest frame.
        """
        return round(seconds / self.frame_s)

    def launched(self, key: Array) -> Flock:
        """
        Draws a flock inside the ellipsoid `axes` shapes, which holds
        `launch_m` cubed for each drone, as `borne` places it, or from
        the Gaussian reference cloud when `uniform` is off. Both draws are
        clipped to `reach_m` horizontally about the center, centered at
        `height_m` and any drone the draw sets under the ground set on it,
        flying the course within `scatter_deg` and climbing where it was
        drawn under the ground, each commanding the velocity it launches at.
        """
        where_key, heading_key = split(key)
        lengths                = array(self.axes) / cbrt(array(self.axes).prod())
        spacing                = self.launch_m if self.uniform else self.spacing_m
        scale  = spacing * cbrt(array(self.drones * 3 / (4 * pi)))
        shape  = (self.drones, 3)
        course = horizontal(self.course_deg)
        basis  = stack(
            [course, horizontal(self.course_deg + 90), array([0.0, 0.0, 1.0])]
        )
        drawn = (
            self.borne(where_key, lengths * scale) if self.uniform
            else normal(where_key, shape)
        )
        offsets = drawn * lengths * scale @ basis
        reach   = linalg.norm(offsets[:, :2], axis=1, keepdims=True)
        offsets = offsets.at[:, :2].multiply(
            minimum(1.0, self.reach_m / maximum(reach, finfo(reach.dtype).tiny))
        )
        scatter    = normal(heading_key, shape) * deg2rad(array(self.scatter_deg))
        velocities = self.cruise_m_s * unit(course + scatter)
        positions  = array((*self.center_m[:2], self.height_m)) + offsets
        velocities = velocities.at[:, 2].set(
            where(positions[:, 2] < 0, abs(velocities[:, 2]), velocities[:, 2])
        )
        return Flock(
            commands   = velocities,
            forces     = zeros_like(offsets),
            positions  = positions.at[:, 2].max(0.0),
            spins      = zeros_like(offsets),
            velocities = velocities
        )

    @model_validator(mode="after")
    def outnumbered(self) -> Self:
        """
        Holds the flock above the neighbor count, since `KDTree.query` fills
        a short row with an index past the last drone.

        Raises:
            ValueError: Where the flock holds no more drones than a drone
                        has neighbors.
        """
        if self.drones <= self.neighbors:
            raise ValueError(
                f"A flock of {self.drones} leaves too few drones for "
                f"{self.neighbors} neighbors each"
            )

        return self

    @model_validator(mode="before")
    @classmethod
    def reached(cls, data: object) -> object:
        """
        Treats a `reach_m` of `None` as an omitted reach, so the field's
        default reads the validated cruise speed.
        """
        if isinstance(data, Mapping) and "reach_m" in data and data["reach_m"] is None:
            kept = dict(data)
            kept.pop("reach_m")
            return kept
        return data

    @model_validator(mode="after")
    def spanned(self) -> Self:
        """
        Holds one turning window past the settling, and the initiating
        flank's turn where the plan sets one, inside the flight, so every
        statistic reads at least one frame, and that turn after the first
        kept frame, which the turn's response reads its headings against.

        Raises:
            ValueError: Where `settled_s` plus `turning_window_s`, or
                        `turn_at_s` under a nonzero `turn_deg`, reaches
                        past the last kept frame, or where that turn starts
                        before the first.
        """
        last_s  = self.frames * self.frame_s
        checked = {
            "settled_s + turning_window_s": self.settled_s + self.turning_window_s
        } | (
            {"turn_at_s": self.turn_at_s} if self.turn_deg else {}
        )
        for name, value in checked.items():
            if value >= last_s:
                raise ValueError(
                    f"`{name}` of {value:g} s reaches past the last frame at "
                    f"{last_s:g} s"
                )

        if self.turn_deg and self.turn_at_s < self.frame_s:
            raise ValueError(
                f"`turn_at_s` of {self.turn_at_s:g} s starts before the first "
                f"frame at {self.frame_s:g} s"
            )

        return self


def horizontal(degrees: float) -> Array:
    """
    Points a horizontal unit vector `degrees` counterclockwise from east.
    """
    angle = deg2rad(degrees)
    return array([cos(angle), sin(angle), 0.0])
