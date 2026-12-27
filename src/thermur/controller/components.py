"""
Holds the components filling each slot of the controller, each borrowed
from another physical system and cited on the page that explains the choice
among them, meaning the headings, the couplings, the noises, the cohesions,
the one contact, the roost, the speeds, the one escape, and the one thermal
response.
"""

from equinox import Module, tree_at
from jax     import Array, grad, hessian
from jax.numpy  import (
    arctan2,
    array,
    asarray,
    clip,
    concat,
    cos,
    cross,
    deg2rad,
    exp,
    expm1,
    eye,
    finfo,
    full,
    linalg,
    log1p,
    maximum,
    minimum,
    newaxis,
    select,
    sign,
    sqrt,
    square,
    trace,
    where,
    zeros,
    zeros_like
)
from math     import inf
from pydantic import Field
from typing   import Annotated, ClassVar, Self

from thermur.controller.schemas  import (
    Alarm,
    Component,
    Escape,
    Heading,
    Noise,
    Observation,
    SKY_NEIGHBORS,
    SKY_RAYS,
    Speed,
    Thermal,
    along,
    optical_depth,
    torque,
    unit
)
from thermur.environment.plant   import Plant
from thermur.environment.schemas import NonNegative, Positive, documented


@documented
class Anisotropic(Component):
    """
    The coupling strengthening a neighbor flying beside a drone over one
    ahead of or behind it, carrying over to alignment the anisotropy of the
    attraction measured between jackdaws.
    """

    across: NonNegative = 1.0
    """
    The added share of `coupling_per_s` for a neighbor directly abeam.
    """

    coupling_per_s: NonNegative = 0.3
    """
    The rate at which a drone aligns with a neighbor directly ahead, in
    reciprocal seconds.
    """

    def __call__(self, observation: Observation) -> Array:
        """
        Weights each neighbor by the squared sine of its bearing off the
        drone's velocity.
        """
        return self.coupling_per_s * (1 + self.across * (1 - square(observation.ahead)))

    def scaled(self, factor: float) -> Self:
        """
        Divides the rate by `factor`, leaving the dimensionless lateral
        share `across` as it stands.
        """
        return tree_at(
            lambda coupling: coupling.coupling_per_s,
            self,
            self.coupling_per_s / factor
        )


@documented
class Centered(Component):
    """
    The cohesion of a starling flock model, pulling a drone toward its
    topological neighbors outside its rear blind angle and its hard sphere,
    weighted by the drone's centrality over every sender its radio holds,
    which falls near zero for a drone deep inside the flock.
    """

    blind_deg: Annotated[float, Field(ge=0, lt=360)] = 90.0
    """
    The angle behind the drone within which a neighbor is left out, in
    degrees, by default the model's 45 degrees to either side.
    """

    sphere_m: Positive = 0.2
    """
    The radius of the hard sphere within which a neighbor pulls nothing,
    in meters, at a starling's scale, by default half a starling's
    wingspan.
    """

    weight_m_s2: NonNegative = 12.5
    """
    The pull of a drone at a centrality of one, in meters per second
    squared, at a starling's scale, by default the model's cohesion weight
    of 1 newton over its bird's mass of 80 grams.
    """

    def __call__(self, observation: Observation) -> Array:
        """
        Multiplies the drone's centrality, the weight, and the sum of the
        bearings of the neighbors it sees past the hard sphere over the
        count of the heard neighbors outside the blind angle, the hard
        sphere's among them.
        """
        counted = (observation.distances > 0) & (
            observation.ahead > -cos(deg2rad(self.blind_deg / 2))
        )
        seen = counted & (observation.distances > self.sphere_m)
        return (
            observation.centrality
            * self.weight_m_s2
            * where(seen[:, None], observation.bearings, 0.0).sum(0)
            / maximum(counted.sum(), 1)
        )

    def scaled(self, factor: float) -> Self:
        """
        Multiplies the hard sphere by `factor` and divides the pull by it,
        as a flock magnified by `factor` at the same speed takes.
        """
        return tree_at(
            lambda centered: (centered.sphere_m, centered.weight_m_s2),
            self,
            (self.sphere_m * factor, self.weight_m_s2 / factor)
        )


@documented
class Centroid(Component):
    """
    The cohesion pulling a drone toward its neighbors' centroid by a spring
    of zero rest length.
    """

    stiffness_per_s2: NonNegative = 0.1
    """
    The acceleration per meter of offset from the centroid, in reciprocal
    square seconds.
    """

    def __call__(self, observation: Observation) -> Array:
        """
        Multiplies the mean offset of the neighbors by the stiffness.
        """
        return self.stiffness_per_s2 * observation.offsets.mean(0)

    def scaled(self, factor: float) -> Self:
        """
        Divides the stiffness by the square of `factor`, as a flock
        magnified by `factor` at the same speed takes.
        """
        return tree_at(
            lambda centroid: centroid.stiffness_per_s2,
            self,
            self.stiffness_per_s2 / factor**2
        )


@documented
class Consensus(Heading):
    """
    The spinless second-order velocity consensus, its speed left free,
    which relaxes a drone's velocity toward its neighbors' at the rate the
    coupling sets and toward the mean of those velocities at `centering`
    times the coupling's mean rate.

    The time derivative of the source's position equation gives the second
    term, whose mean over the neighbors stands in for the source's mean over
    the whole flock.
    """

    centering: NonNegative = 2e-4
    """
    The rate at which a drone's velocity relaxes toward its neighbors' mean,
    as a share of the coupling's mean rate per neighbor, by default the
    source's aggregation strength of 0.01 over its alignment strength of 50
    per neighbor, so it carries to any scale the coupling does.
    """

    steering: ClassVar[bool] = False
    """
    Lets the pull change the drone's speed beside the speed slot.
    """

    def __call__(self, observation: Observation) -> Array:
        """
        Sums the weighted differences in velocity with each neighbor beside
        the relaxation toward their mean.
        """
        differences = observation.neighbors - observation.velocity
        return observation.weights @ differences + (
            self.centering * observation.weights.mean() * differences.mean(0)
        )


@documented
class Constant(Component):
    """
    The coupling holding one rate over every topological neighbor.
    """

    coupling_per_s: NonNegative = 0.904
    """
    The rate at which a drone aligns with each neighbor, in reciprocal
    seconds, at a starling's scale, by default the relaxation rate inferred
    from the dynamics of starling flocks spread over 7 neighbors,
    `1 / (7 * 0.158)`, where 0.158 seconds is the geometric mean of the
    flocks' relaxation times.
    """

    def __call__(self, observation: Observation) -> Array:
        """
        Gives each neighbor the same weight.
        """
        return full(observation.distances.shape, self.coupling_per_s)

    def scaled(self, factor: float) -> Self:
        """
        Divides the rate by `factor`, since a flock magnified by `factor` at
        the same speed takes `factor` times as long over each length.
        """
        return tree_at(
            lambda coupling: coupling.coupling_per_s,
            self,
            self.coupling_per_s / factor
        )


@documented
class Cruise(Speed):
    """
    The speed control of a starling flock model, relaxing a drone's speed
    along its heading toward the cruise speed, so a drone left behind in a
    turn catches up and one pushed ahead falls back.
    """

    cruise_m_s: Positive = 10.0
    """
    The speed the drone relaxes toward, in meters per second, by default the
    model's cruise speed of 10 meters per second, which the plan launches
    the flock at.
    """

    relaxation_s: Positive = 1.0
    """
    The time over which the drone's speed relaxes toward `cruise_m_s`, in
    seconds, at a starling's scale, by default the model's speed control of
    1 second.
    """

    def __call__(self, observation: Observation) -> Array:
        """
        Divides the drone's shortfall from `cruise_m_s` by `relaxation_s`,
        directed along its velocity.
        """
        return (
            (self.cruise_m_s - linalg.norm(observation.velocity))
            * unit(observation.velocity)
            / self.relaxation_s
        )

    def scaled(self, factor: float) -> Self:
        """
        Multiplies the relaxation time by `factor`, since a flock magnified
        by `factor` at the same speed takes `factor` times as long over
        each length.
        """
        return tree_at(
            lambda cruise: cruise.relaxation_s,
            self,
            self.relaxation_s * factor
        )

    def stiffness(self, cruise: float, speed: float) -> Array:
        """
        Gives the rate at which the relaxation restores a speed displaced
        from `cruise_m_s`, in reciprocal seconds, the same at every speed.
        """
        return asarray(1 / self.relaxation_s)


@documented
class Delayed(Heading):
    """
    The alignment on neighbor states `lag_s` old, from time-delayed
    dynamics.
    """

    lag_s: Positive = 0.5
    """
    The age of the neighbor states the slot reads, in seconds.
    """

    def __call__(self, observation: Observation) -> Array:
        """
        Sums the weighted differences between each neighbor's delayed
        velocity and the drone's own.
        """
        return observation.weights @ (observation.delayed - observation.velocity)


@documented
class Elastic(Component):
    """
    The cohesion joining a drone to each neighbor by a linear spring of
    nonzero rest length, from active elastic matter.
    """

    rest_m: Positive = 18.0
    """
    The spring's rest length, in meters.
    """

    stiffness_per_s2: NonNegative = 0.024
    """
    The acceleration per meter of stretch, in reciprocal square seconds.
    """

    def __call__(self, observation: Observation) -> Array:
        """
        Sums each neighbor's pull along its bearing, a push once it sits
        inside the rest length.
        """
        stretch = self.stiffness_per_s2 * (observation.distances - self.rest_m)
        return stretch @ observation.bearings

    def scaled(self, factor: float) -> Self:
        """
        Multiplies the rest length by `factor` and divides the stiffness
        by its square, as a flock magnified by `factor` at the same speed
        takes.
        """
        return tree_at(
            lambda elastic: (elastic.rest_m, elastic.stiffness_per_s2),
            self,
            (self.rest_m * factor, self.stiffness_per_s2 / factor**2)
        )


@documented
class Zigzag(Module):
    """
    The zig of a starling agitation wave, a push to one side across the
    heading and back that leaves the heading where it was, with the measured
    reaction after which a starling starts it.
    """

    accel_m_s2: NonNegative = 12.5
    """
    The push across the heading, in meters per second squared, at a
    starling's scale, by default the model's zig force of 1 newton over its
    bird's mass of 80 grams.
    """

    back_s: Positive = 0.30
    """
    The time the drone pushes back toward its first heading, in seconds,
    at a starling's scale.
    """

    reaction_s: NonNegative = 0.076
    """
    The time between a cue and the start of the zig, in seconds, at a
    starling's scale, by default the reaction time of a starling.
    """

    side_s: Positive = 0.25
    """
    The time the drone pushes to its side, in seconds, at a starling's
    scale.
    """

    @property
    def zig_s(self) -> float:
        """
        Adds the time the drone pushes to its side to the time it pushes
        back, in seconds.
        """
        return self.side_s + self.back_s

    def push(self, outbound: Array, side: Array) -> Array:
        """
        Signs `accel_m_s2` for a push across the heading, toward `side`
        while `outbound` holds and away from it otherwise, positive to the
        left.
        """
        return side * self.accel_m_s2 * where(outbound, 1.0, -1.0)


@documented
class Excitable(Escape, Zigzag):
    """
    The excitable medium of a stadium's Mexican wave run on the neighbor
    graph, each drone moving through the `Alarm` states as the cells of a
    Greenberg-Hastings medium do, with the alertness of a starling escape
    model built from a stimulus only the fire produces.

    The alertness relaxes toward `exp(-sqrt(d / alarm_m))`, `d` being the
    drone's distance to the burning front, the falloff `exp(-sqrt(d) /
    sigma)` of the starling model with `sigma` the square root of `alarm_m`,
    air holding no front reading as no stimulus, and the drone is alarmed
    while its alertness holds at or above `exp(-1)`. A resting or alarmed
    drone starts a countdown at the end of the step in which it first hears
    a neighbor firing. The countdown lasts `reaction_s` less the radio's
    delay, at least one step. The drone fires at the end of the first step
    that exhausts the countdown. An alarmed drone hearing none also fires
    on its own at its alertness over `firing_s + refractory_s`, only while
    the stimulus stands above the alertness it held a step before, which
    lags the stimulus by `relaxation_s`, so only a drone whose reading rises
    along its own path fires unprompted. A drone fires for `firing_s`, after
    which it rests from firing for `refractory_s`, the states its neighbors
    hear.

    A firing drone runs the zig of a starling agitation wave, pushing
    toward the side of its heading on which the direction down the alertness
    plane lies and then back, so it steps away from the fire and keeps its
    heading. A drone firing on its own takes the side from the plane its
    heard neighbors' alertness fits against their offsets, and a drone set
    off by others takes the side most of its firing neighbors hold. The side
    is zero, and the drone holds its course, where no plane fits, the slope
    lies along the heading, or the firing neighbors split evenly.

    The zig is off by default, `accel_m_s2` being 0, so the states pass from
    drone to drone while no command changes.
    """

    accel_m_s2: NonNegative = 0.0
    """
    The push of a firing drone across its heading, in meters per second
    squared, at a starling's scale. It is 0 by default, which turns the zig
    off, because the zig has not lowered the heat a drone takes. The
    starling model's zig force of 1 newton over its bird's mass of 80 grams
    is 12.5.
    """

    alarm_m: Positive = 50.0
    """
    The distance to the burning front within which a drone's alertness
    settles at or above the alarm, in meters at a drone's own scale, by
    default the radio's range.
    """

    firing_s: Positive = 3.5 / 2.88 / 2
    """
    The time a drone fires, in seconds, at a starling's scale, by default
    half the time a starling agitation wave lasts per pulse, 3.5 s across
    2.88 pulses.
    """

    refractory_s: Positive = 3.5 / 2.88 / 2
    """
    The time after firing during which the drone fires no more, in seconds,
    at a starling's scale, by default the other half of that time, so a
    drone the fire holds alarmed fires at most once per pulse.
    """

    relaxation_s: Positive = 1.0
    """
    The time over which the alertness relaxes toward the stimulus, in
    seconds, by default the reciprocal of the starling model's decay rate
    of 1 per second.
    """

    def __call__(self, observation: Observation) -> Array:
        """
        Runs a firing drone's zig toward the side its state holds, pushing
        for `side_s` and back for `back_s` of its firing.
        """
        held    = observation.alarm
        spent_s = self.firing_s - held[2]
        return where(
            (held[0] == Alarm.FIRING) & (spent_s < self.zig_s),
            self.push(spent_s < self.side_s, held[3]),
            0.0
        ) * left(observation.velocity)

    def excited(
        self,
        delay_s     : float,
        draws       : Array,
        observation : Observation,
        step_s      : float
    ) -> Array:
        """
        Steps one drone's escape state by `step_s`, relaxing its alertness
        toward the stimulus and moving it through the `Alarm` states:

        - A resting or alarmed drone that first hears a neighbor firing
          takes the majority's side and waits `reaction_s` less the radio's
          `delay_s`, at least one step, then fires
        - One hearing no firing neighbor fires where the first of `draws`
          falls below the chance its own alertness sets within the step
        - A firing drone counts its time down, then moves on to
          `refractory_s`
        - A refractory drone counts its time down, then returns to the
          alarm its alertness sets
        """
        alarm, alertness, left_s, side = observation.alarm
        stimulus = exp(
            -sqrt(observation.air.get("front", inf) / self.alarm_m)
        )
        alert   = stimulus + (alertness - stimulus) * exp(-step_s / self.relaxation_s)
        alarmed = where(alert >= exp(-1.0), Alarm.ALARMED, Alarm.RESTING)
        firing  = observation.filled & (observation.alarms[:, 0] == Alarm.FIRING)
        own     = where(
            (alarmed == Alarm.ALARMED) & (stimulus > alertness),
            alert,
            0.0
        ) / (self.firing_s + self.refractory_s)
        counted = left_s - step_s
        ended   = counted <= 0
        ready   = alarm <= Alarm.ALARMED
        waiting = ready & (left_s > 0)
        fresh   = ready & ~waiting
        fired   = waiting & ended
        slope   = downhill(observation)
        aside   = slope @ left(observation.velocity)
        lean    = where(
            abs(aside) > finfo(slope.dtype).resolution * linalg.norm(slope),
            sign(aside),
            0.0
        )
        return select(
            [
                fired | fresh & ~firing.any() & (draws[0] < -expm1(-own * step_s)),
                fresh & firing.any(),
                waiting,
                (alarm == Alarm.FIRING) & ended,
                (alarm >= Alarm.FIRING) & ~ended
            ],
            [
                asarray([Alarm.FIRING, alert, self.firing_s, where(fired, side, lean)]),
                asarray(
                    [
                        alarmed, alert,
                        maximum(self.reaction_s - delay_s, step_s),
                        sign(where(firing, observation.alarms[:, 3], 0.0).sum())
                    ]
                ),
                asarray([alarmed, alert, counted, side]),
                asarray([Alarm.REFRACTORY, alert, self.refractory_s, 0.0]),
                asarray([alarm, alert, counted, side])
            ],
            asarray([alarmed, alert, 0.0, 0.0])
        )

    def scaled(self, factor: float) -> Self:
        """
        Multiplies the times by `factor` and divides the push by it, as a
        flock magnified by `factor` at the same speed takes, leaving the
        distance to the front and the relaxation of the alertness, which are
        the fire's and a drone's own at any spacing.
        """
        return tree_at(
            lambda escape: (
                escape.accel_m_s2, escape.back_s, escape.firing_s,
                escape.reaction_s, escape.refractory_s, escape.side_s
            ),
            self,
            (
                self.accel_m_s2 / factor,
                self.back_s * factor,
                self.firing_s * factor,
                self.reaction_s * factor,
                self.refractory_s * factor,
                self.side_s * factor
            )
        )


@documented
class Fitted(Component):
    """
    The cohesion on the form fitted to pairs of rummy-nose tetras,
    an attraction rising with distance from `rest_m` and falling past
    `range_m`, scaled by the neighbor's bearing off the drone's velocity.
    """

    bearing: NonNegative = 0.5
    """
    The share by which a neighbor ahead pulls harder and one behind pulls
    less.
    """

    range_m: Positive = 40.0
    """
    The distance past which the attraction falls, in meters.
    """

    rest_m: Positive = 18.0
    """
    The distance at which the attraction changes sign, in meters.
    """

    stiffness_per_s2: NonNegative = 0.024
    """
    The acceleration per meter past `rest_m`, in reciprocal square seconds.
    """

    def __call__(self, observation: Observation) -> Array:
        """
        Sums each neighbor's attraction along its bearing.
        """
        distances = observation.distances
        pull      = (
            self.stiffness_per_s2
            * (distances - self.rest_m)
            / (1 + square(distances / self.range_m))
            * (1 + self.bearing * observation.ahead)
        )
        return pull @ observation.bearings

    def scaled(self, factor: float) -> Self:
        """
        Multiplies the lengths by `factor` and divides the stiffness by its
        square, leaving the dimensionless bearing share as it stands.
        """
        return tree_at(
            lambda fitted: (fitted.range_m, fitted.rest_m, fitted.stiffness_per_s2),
            self,
            (
                self.range_m * factor,
                self.rest_m * factor,
                self.stiffness_per_s2 / factor**2
            )
        )


@documented
class HardSphere(Component):
    """
    The separation of a starling flock model, pushing a drone from each
    topological neighbor at full strength inside a hard sphere the width
    of a wingspan and along a halved Gaussian past it, averaged over the
    neighbors.

    The model's equation prints the Gaussian as `exp(-(d - r_h)**2 /
    sigma**2)`, whereas its text calls `sigma` a standard deviation, and the
    slot takes the text's reading.
    """

    sphere_m: Positive = 0.2
    """
    The radius of the hard sphere, in meters, at a starling's scale, by
    default half a starling's wingspan.
    """

    spread_m: Positive = 0.461
    """
    The standard deviation of the Gaussian past the hard sphere, in meters,
    at a starling's scale, by default the one leaving the push at a
    hundredth of its strength at the separation radius of 1.6 meters the
    model sets for its flock of 781 birds, `(1.6 - 0.2) / sqrt(2 * ln 100)`.
    """

    weight_m_s2: NonNegative = 12.5
    """
    The push at full strength, in meters per second squared, at a
    starling's scale, by default the model's separation weight of 1 newton
    over its bird's mass of 80 grams.
    """

    def __call__(self, observation: Observation) -> Array:
        """
        Averages over the heard neighbors the push against each bearing,
        `exp(-(d - sphere_m)**2 / (2 * spread_m**2))` past the hard sphere
        and one inside it.
        """
        heard = observation.distances > 0
        past  = maximum(observation.distances - self.sphere_m, 0.0)
        push  = where(heard, exp(-square(past / self.spread_m) / 2), 0.0)
        return -self.weight_m_s2 * (push @ observation.bearings) / maximum(
            heard.sum(),
            1
        )

    def scaled(self, factor: float) -> Self:
        """
        Multiplies the lengths by `factor` and divides the push by it, as a
        flock magnified by `factor` at the same speed takes.
        """
        return tree_at(
            lambda hard: (hard.spread_m, hard.sphere_m, hard.weight_m_s2),
            self,
            (self.spread_m * factor, self.sphere_m * factor, self.weight_m_s2 / factor)
        )


@documented
class Home(Component):
    """
    The roost term of a starling flock model, pulling a drone back toward
    a band about the roost's height in proportion to its distance outside
    it, which keeps the flock flat while leaving its depth to grow with its
    size, beside a smooth chiral orbital return outside an inner free disk
    around the roost, so flocks approaching the rim radially bank coherently
    in one direction instead of bisecting across the radial axis.

    The pull also opposes the drone's climb over the ground at twice the
    square root of the stiffness, which damps the height critically outside
    the band.
    """

    band_m: NonNegative = 5.33
    """
    The depth of the band centered on `height_m` that no pull acts in, in
    meters, at a starling's scale, by default the thickness measured on the
    starling flock of 781 birds, whose counterpart in the starling model
    sets that scale.
    """

    bound_m_s2: Positive = Plant().level_m_s2
    """
    The largest turning acceleration, in meters per second squared, by
    default the plant's bound on a horizontal acceleration.
    """

    center_m: tuple[float, float] = (1000.0, 1000.0)
    """
    The disk's center east and north, in meters, by default the launch's.
    """

    free_share: Annotated[float, Field(ge=0, lt=1)] = 0.6
    """
    The share of the turning radius forming the inner free disk where no
    horizontal roost return acts.
    """

    height_m: float | None = None
    """
    The height of the band's middle, in meters above the ground, by default
    that of the launch's center, which `Composite.from_settings` reads from
    the plan and raises with the launch for a flock of more than 1,026
    drones, a value set here holding as it is.
    """

    margin_k: Positive = 2.85
    """
    The heat strain at which the horizontal return ends, in kelvin of body
    temperature, by default the lowest lethal body temperature of towhees
    Freeman et al. (2020) report from Dawson (1954), 46.2 C, less the mean of
    the two body temperatures Torre-Bueno (1976) reports for starlings in
    flight, 43.35 C.
    """

    orbit: float = 1.0
    """
    The chiral tangential share of the orbital return relative to the
    inward radial pull, positive for counterclockwise banking around the
    roost.
    """

    radius_m: Positive = 1000.0
    """
    The disk's radius, in meters.
    """

    settling_s: Positive = 569.0
    """
    The time constant of the heat a bird stores, in seconds, by default its
    heat capacity over its dry heat loss per kelvin, 80 grams at the 3.47
    joules per gram and kelvin Léger and Larochelle (2006) take from Hart
    (1951) for a pigeon's body, over the 10.0 watts Ward et al. (1999)
    measure from a starling across the 20.5 K between its body and air at
    22.8 C.
    """

    stiffness_per_s2: NonNegative = 2.5
    """
    The acceleration toward the band per meter outside it, in
    reciprocal square seconds, at a starling's scale, by default the
    starling model's vertical weight of 0.2 newtons per meter over its
    bird's mass of 80 grams, read per meter since the model multiplies it by
    the height away, although its table of parameters lists it in newtons.
    """

    unstrained_k: Positive = 298.15
    """
    The air temperature past which a bird stores heat, in kelvin, by default
    25 C, above which Ward et al. (1999) report wind-tunnel starlings
    reluctant to fly for long.
    """

    def __call__(self, observation: Observation) -> Array:
        """
        Pulls the drone along the vertical by `vertical`, leaves it free
        horizontally inside `free_share` of its turning radius, and outside
        that inner free disk ramps a chiral inward-orbital acceleration
        quadratically up to `bound_m_s2` at the turning radius and beyond,
        combining the inward radial vector with `orbit` times the outward
        alignment along the counterclockwise tangent so radial approaches
        bank coherently in one direction without sign flips. The horizontal
        part is weighted by the share of `margin_k` the drone's heat strain
        has left, so it weakens as the strain grows and returns as it fades.
        """
        ground      = (observation.velocity + observation.wind)[:2]
        outward     = observation.position[:2] - asarray(self.center_m)
        radius      = linalg.norm(outward)
        turning     = maximum(self.turning_m(linalg.norm(ground)), 0.0)
        free        = self.free_share * turning
        span        = maximum(turning - free, finfo(radius).tiny)
        strength    = self.bound_m_s2 * square(clip((radius - free) / span, 0.0, 1.0))
        radial      = unit(outward)
        tangent     = asarray([-radial[1], radial[0]])
        heading     = unit(ground)
        outwardness = 0.5 * (1.0 + radial @ heading)
        direction   = unit(-radial + self.orbit * outwardness * tangent)
        lateral     = clip(1 - observation.strain / self.margin_k, 0.0, 1.0) * where(
            radius > free,
            strength * (direction - direction @ heading * heading),
            zeros_like(outward)
        )
        return concat([lateral, asarray([self.vertical(observation)])])

    def scaled(self, factor: float) -> Self:
        """
        Multiplies the band by `factor` and divides the stiffness by its
        square, as a flock magnified by `factor` at the same speed takes,
        and leaves the disk and the orbital return at a drone flock's own
        values.
        """
        return tree_at(
            lambda home: (home.band_m, home.stiffness_per_s2),
            self,
            (self.band_m * factor, self.stiffness_per_s2 / factor**2)
        )

    def strained(self, observation: Observation, step_s: float) -> Array:
        """
        Relaxes the drone's heat strain over `step_s` toward the excess of
        its air over `unstrained_k`, at the rate `settling_s` sets, leaving
        it as it stands in air holding no temperature.

        Returns:
            The heat strain, in kelvin of body temperature.
        """
        if "temperature" not in observation.air:
            return observation.strain
        load = maximum(observation.air["temperature"] - self.unstrained_k, 0.0)
        return load + (observation.strain - load) * exp(-step_s / self.settling_s)

    def turning_m(self, speed_m_s: float | Array) -> float | Array:
        """
        Computes the radius a drone at `speed_m_s` holds inside the disk
        through its turn, `radius_m` less twice the speed squared over
        `bound_m_s2`, the distance the speed takes to turn at the bound.
        """
        return self.radius_m - 2 * speed_m_s**2 / self.bound_m_s2

    def vertical(self, observation: Observation) -> Array:
        """
        Pulls the drone toward the band by `stiffness_per_s2` times its
        height outside it and against its climb over the ground by twice the
        stiffness's square root.
        """
        away = observation.position[2] - (
            150.0 if self.height_m is None else self.height_m
        )
        return (
            -self.stiffness_per_s2 * (
                away - clip(away, -self.band_m / 2, self.band_m / 2)
            )
            - 2 * sqrt(
                self.stiffness_per_s2
            ) * (observation.velocity + observation.wind)[2]
        )


@documented
class Intrinsic(Noise):
    """
    The noise of finite numbers, which a drone copying one neighbor at a
    time takes on beside a spontaneous part, its diffusion approximation
    growing with the disagreement among the neighbors.
    """

    copying_per_s: NonNegative = 1.0
    """
    The rate at which a drone copies a neighbor, in reciprocal seconds.
    """

    spontaneous: NonNegative = 3.7
    """
    The amplitude where every neighbor agrees, in meters per second per root
    second.
    """

    def amplitudes(self, observation: Observation) -> tuple[Array, Array]:
        """
        Adds the variance per axis of a copy at `copying_per_s` to the
        spontaneous variance, leaving the force undriven.
        """
        disagreement = square(observation.neighbors - observation.velocity).sum(-1)
        command      = sqrt(
            square(self.spontaneous) + self.copying_per_s * disagreement.mean() / 3
        )
        return command, zeros_like(command)

    def scaled(self, factor: float) -> Self:
        """
        Divides the copying rate by `factor` and the spontaneous amplitude
        by its square root, keeping both variance terms on one scale.
        """
        return tree_at(
            lambda intrinsic: (intrinsic.copying_per_s, intrinsic.spontaneous),
            self,
            (self.copying_per_s / factor, self.spontaneous / factor**0.5)
        )


@documented
class Kinetic(Thermal):
    """
    The thermal response of a fish school tracking a field of light no one
    fish resolves, each drone speeding up along its command and aligning
    faster with its neighbors as the air at its own position runs hotter
    than the ambient profile, so a flock reading different values across
    it turns toward its slower, cooler side, the gradient emerging from the
    neighbors rather than from any one drone.

    Air cooler than the ambient profile reads as no excess.
    """

    aligning_per_k: NonNegative = 0.05
    """
    The rise of the rate at which a drone aligns with each neighbor, as a
    share of the coupling's rate per kelvin of excess, by default the value
    doubling the rate at the parametric threat's anomaly of 20 K.
    """

    speeding_m_s2_k: NonNegative = 0.26
    """
    The acceleration along a drone's command per kelvin of excess, in meters
    per second squared, at a starling's scale, by default the value holding
    the cruise's steady speed at the plant's level bound at the parametric
    threat's anomaly of 20 K, the 5.2 m/s from the cruise's 10 m/s to the
    bound's 15.2 m/s over 20 K and the cruise's relaxation of 1 s, or about
    0.0076 at a drone flock's scale.
    """

    def __call__(self, observation: Observation) -> Array:
        """
        Pushes the drone along its command by `speeding_m_s2_k` times the
        excess.
        """
        return (
            self.speeding_m_s2_k
            * maximum(observation.air["excess"], 0.0)
            * unit(observation.velocity)
        )

    def aligning(self, observation: Observation) -> Array:
        """
        Scales every neighbor's rate by one plus `aligning_per_k` times
        the excess.
        """
        return full(
            observation.distances.shape,
            1 + self.aligning_per_k * maximum(observation.air["excess"], 0.0)
        )

    def scaled(self, factor: float) -> Self:
        """
        Divides the push by `factor`, as the cruise's relaxation time
        multiplies by it, so an excess holds the same steady speed at every
        scale, leaving the alignment, a share of the coupling's rate, as
        it stands.
        """
        return tree_at(
            lambda kinetic: kinetic.speeding_m_s2_k,
            self,
            self.speeding_m_s2_k / factor
        )


@documented
class Marginal(Speed):
    """
    The speed channel of marginal confinement, in which a drone imitates its
    neighbors' speeds at the rates the coupling sets and is held about the
    cruise speed by a potential rising as the fourth power of the difference
    of the squared speeds, flat at the cruise speed itself.
    """

    amplitude: NonNegative = 1.0
    """
    The amplitude of the random increments of the speed, in meters per second
    per root second, at a starling's scale.
    """

    confinement_per_s: Positive = 0.2
    """
    The strength of the potential, in reciprocal seconds, at a starling's
    scale.
    """

    def __call__(self, observation: Observation) -> Array:
        """
        Sums the weighted differences between each neighbor's speed and the
        drone's own along its velocity, beside the force of the potential.
        """
        velocity  = observation.velocity
        imitation = observation.weights @ (
            linalg.norm(observation.neighbors, axis=-1) - linalg.norm(velocity)
        )
        return imitation * unit(velocity) - grad(self.potential, argnums=1)(
            observation.cruise,
            velocity
        )

    def kicked(self, increment: Array, observation: Observation) -> Array:
        """
        Scales the part of a unit Brownian increment along the drone's
        command by `amplitude`.
        """
        return self.amplitude * along(increment, observation.velocity)

    def potential(self, cruise: Array, velocity: Array) -> Array:
        """
        Computes the confining potential at `velocity` about the speed
        `cruise`, in square meters per cubic second.
        """
        return (
            self.confinement_per_s / cruise**6 * (velocity @ velocity - cruise**2) ** 4
        )

    def scaled(self, factor: float) -> Self:
        """
        Divides the speed noise amplitude by the square root of `factor`
        and the confinement strength by `factor`, holding the speed spread
        invariant under magnification.
        """
        return tree_at(
            lambda marginal: (marginal.amplitude, marginal.confinement_per_s),
            self,
            (self.amplitude / factor**0.5, self.confinement_per_s / factor)
        )

    def stiffness(self, cruise: float, speed: float) -> Array:
        """
        Computes the curvature of the potential along the velocity at
        `speed`, in reciprocal seconds, the rate at which the force restores
        a speed displaced from it.
        """
        return hessian(self.potential, argnums=1)(
            cruise,
            array([speed, 0.0, 0.0])
        )[0, 0]


@documented
class Metric(Component):
    """
    The coupling holding `Constant`'s rate until the air at the drone runs
    `onset_k` hotter than the ambient, where it weights only the neighbors
    within `range_m`, the rule measured on jackdaws mobbing a predator.
    """

    coupling_per_s: NonNegative = 0.6
    """
    The rate at which a drone aligns with each neighbor it weights, in
    reciprocal seconds.
    """

    onset_k: float = 5.0
    """
    The excess air temperature past which the rule turns metric, in kelvin.
    """

    range_m: Positive = 25.0
    """
    The distance within which a neighbor counts while the rule is metric, in
    meters.
    """

    def __call__(self, observation: Observation) -> Array:
        """
        Weights each neighbor by the rate, dropping those past `range_m`
        once the excess reaches the onset.
        """
        return self.coupling_per_s * where(
            (observation.air["excess"] >= self.onset_k)
            & (observation.distances > self.range_m),
            0.0,
            1.0
        )

    def scaled(self, factor: float) -> Self:
        """
        Divides the rate by `factor` and multiplies the metric range by it,
        leaving the thermal onset in kelvin as it stands.
        """
        return tree_at(
            lambda metric: (metric.coupling_per_s, metric.range_m),
            self,
            (self.coupling_per_s / factor, self.range_m * factor)
        )


@documented
class Overdamped(Heading):
    """
    The overdamped limit of the inertial spin model at a constant speed, in
    which a drone's heading relaxes toward its neighbors' with no spin.
    """

    def __call__(self, observation: Observation) -> Array:
        """
        Sums the weighted differences between each neighbor's velocity and
        the drone's own.
        """
        return observation.weights @ (observation.neighbors - observation.velocity)


@documented
class InertialSpin(Overdamped):
    """
    The inertial spin model, in which the pull of the neighbors drives a
    spin under an inertia and a friction and the spin turns the command, so
    a turn travels as a wave rather than spreading by diffusion.

    The other slots' forces turn the command directly, as a force on the
    command rather than on the spin, and the model reduces to `Overdamped`
    at a `friction` of one as `inertia_s` falls to zero.
    """

    friction: Positive = 0.3
    """
    The friction on the spin, which relaxes it at `friction / inertia_s`.
    """

    inertia_s: Positive = 0.00187
    """
    The inertia of the spin, in seconds, at a starling's scale, by default
    the one carrying a turn across the launch at 30 meters per second, the
    middle of the 20 to 40 measured on turning starling flocks, `7 * 0.904 *
    1.264**2 / (6 * 30**2)`, where 1.264 meters is the launch's
    root-mean-square distance to its seven neighbors at a starling's scale
    and 6 is the three-dimensional coordination factor `2d`.
    """

    def damping(self, observation: Observation) -> Array:
        """
        Computes what the friction takes from the drone's spin, `friction`
        times the spin itself, in radians per second.
        """
        return self.friction * observation.spin

    def kicked(self, increment: Array, observation: Observation) -> tuple[Array, Array]:
        """
        Passes the torque of a Brownian increment of the command across
        it to the spin, scaled by the square root of `friction` over
        `inertia_s`, which leaves the overdamped heading's noise at a
        `friction` of one as `inertia_s` falls to zero.

        Args:
            increment: The increment of the command, in meters per second.
            observation: What the drone senses.

        Returns:
            The increment of the drone's command, in meters per second, and
            of its spin, in radians per second.
        """
        return (
            zeros_like(increment),
            sqrt(self.friction) * torque(
                increment,
                observation.velocity
            ) / self.inertia_s
        )

    def scaled(self, factor: float) -> Self:
        """
        Multiplies the inertia by `factor`, as a flock magnified by `factor`
        at the same speed takes, leaving the friction, a ratio of rates, as
        it stands.
        """
        return tree_at(
            lambda spin: spin.inertia_s,
            self,
            self.inertia_s * factor
        )

    def steered(self, force: Array, observation: Observation) -> tuple[Array, Array]:
        """
        Turns the command at the drone's spin and at the rate `force` turns
        it, which carries the spin with the command, and relaxes the spin
        toward the torque of the pull.

        Args:
            force: The other slots' acceleration on the drone, in meters per
                   second squared.
            observation: What the drone senses, its weights set.

        Returns:
            The rate of the drone's command, in meters per second squared,
            and of its spin, in radians per second squared.
        """
        command = observation.velocity
        spin    = observation.spin
        turning = torque(force, command)
        return (
            cross(spin + turning, command),
            (torque(
                self(observation),
                command
            ) - self.damping(observation)) / self.inertia_s
            + cross(turning, spin)
        )


@documented
class Conserved(InertialSpin):
    """
    The inertial spin whose friction acts on the differences between a
    drone's spin and each neighbor's, the discrete Laplacian of the fully
    conserved inertial spin model, which exerts no friction on the total
    spin of the flock and keeps the spin waves of the ordered phase.

    The noise still reaches each drone alone, where the source's reaches
    each pair of neighbors with opposite signs, since a drone's slot draws
    only its own increment, so the uniform mode of the spin takes noise and
    no friction.
    """

    friction: Positive = 0.1
    """
    The friction on the differences in spin, which relaxes a drone's spin
    toward its neighbors' mean at `friction / inertia_s`, by default the one
    of the 12 values from 0.003 to 3 tried at which the mean polarization
    over 30, 100, and 200 drones came nearest 0.96, since none held it at 0.96.
    """

    def damping(self, observation: Observation) -> Array:
        """
        Computes `friction` times the mean difference between the drone's
        spin and each neighbor's, a rank no sender fills reading the drone's
        own spin and so adding none.
        """
        return self.friction * (observation.spin - observation.spins).mean(0)


@documented
class Nonmutual(InertialSpin):
    """
    The inertial spin under nonmutual torques, in which a neighbor ahead of
    a drone turns it harder than one behind does, so the torque two drones
    exert on each other differs.
    """

    asymmetry: Annotated[float, Field(ge=0, le=1)] = 0.5
    """
    The added share of a neighbor's weight per unit cosine of its bearing off
    the drone's velocity, which takes the weight of a neighbor straight behind
    to zero at one.
    """

    def __call__(self, observation: Observation) -> Array:
        """
        Sums the differences in velocity with each neighbor, weighted by the
        coupling and by the neighbor's bearing.
        """
        return observation.weights * (1 + self.asymmetry * observation.ahead) @ (
            observation.neighbors - observation.velocity
        )


@documented
class Persistent(Noise):
    """
    The random force of an inertial active Ornstein-Uhlenbeck particle,
    relaxing with a persistence time and entering the acceleration as a
    continuous term.
    """

    persistence_s: Positive = 1.0
    """
    The time over which the force decorrelates, in seconds.
    """

    strength_m_s2: NonNegative = 3.8
    """
    The root-mean-square force per axis, in meters per second squared.
    """

    def __call__(self, observation: Observation) -> Array:
        """
        Adds the force the drone holds to its acceleration.
        """
        return observation.force

    def amplitudes(self, observation: Observation) -> tuple[Array, Array]:
        """
        Drives the force alone, at `strength_m_s2 * sqrt(2 /
        persistence_s)`.
        """
        force = self.strength_m_s2 * sqrt(2 / self.persistence_s)
        return zeros_like(force), force

    def relaxation(self, observation: Observation) -> Array:
        """
        Decays the force over `persistence_s`.
        """
        return -observation.force / self.persistence_s

    def scaled(self, factor: float) -> Self:
        """
        Multiplies the persistence time by `factor` and divides the force
        strength by it, as a flock magnified by `factor` at the same speed
        takes.
        """
        return tree_at(
            lambda persistent: (persistent.persistence_s, persistent.strength_m_s2),
            self,
            (self.persistence_s * factor, self.strength_m_s2 / factor)
        )


@documented
class Projection(Component):
    """
    The optical-depth projection cohesion of a visual flock model,
    evaluating Beer-Lambert radiative-transfer optical depth across a
    64-direction Fibonacci sphere from the bearings and distances of
    every sender the drone's `Observation` holds, combining silhouette
    edge-contrast steering with homeostatic regulation toward a target sky
    visibility near marginal opacity.
    """

    edge_m_s2: NonNegative = 6.0
    """
    The steering weight toward silhouette edge contrast, in meters per
    second squared, at a starling's scale.
    """

    homeostasis_m_s2: NonNegative = 220.0
    """
    The steering weight regulating perceived sky visibility toward
    `target_visibility`, in meters per second squared, at a starling's
    scale.
    """

    opacity_scale: Positive = 3.0
    """
    The peak single-bird optical depth along a sender's center ray,
    dimensionless, setting a single silhouette at 95% opacity on axis.
    """

    radius_m: Positive = 0.34
    """
    The angular reference silhouette radius of a neighbor, in meters, at a
    starling's scale.
    """

    target_visibility: Annotated[float, Field(gt=0, lt=1)] = 0.50
    """
    The target local unoccluded sky fraction evaluated over the senders in
    `Observation`, holding global flock visibility near marginal opacity.
    """

    def __call__(self, observation: Observation) -> Array:
        """
        Computes radiative-transfer transmittance over the 64-direction
        Fibonacci sphere from the held senders in `observation`,
        steering along the silhouette edge-contrast direction and
        descending the quadratic visibility error `0.5 * (visibility -
        target_visibility)**2` with respect to the drone's position.
        """
        rays  = asarray(SKY_RAYS)
        heard = observation.heard_distances > 0

        def sky_from(shift: Array) -> Array:
            """
            Evaluates mean sky visibility for a virtual displacement
            `shift`.
            """
            safe      = where(heard[:, None], observation.heard_offsets - shift, 1.0)
            distances = where(heard, linalg.norm(safe, axis=-1), 0.0)
            bearings  = where(
                heard[:, None],
                safe / maximum(distances, finfo(distances).tiny)[:, None],
                0.0
            )
            return exp(
                -optical_depth(
                    bearings      = bearings,
                    distances     = distances,
                    opacity_scale = self.opacity_scale,
                    radius_m      = self.radius_m,
                    rays          = rays
                )
            ).mean()

        transmittance = exp(
            -optical_depth(
                bearings      = observation.heard_bearings,
                distances     = observation.heard_distances,
                opacity_scale = self.opacity_scale,
                radius_m      = self.radius_m,
                rays          = rays
            )
        )
        opacity  = 1.0 - transmittance
        contrast = maximum(
            sqrt(
                square(opacity[:, None] - opacity[asarray(SKY_NEIGHBORS)]).mean(1)
                + 1e-12
            ) - 1e-6,
            0.0
        )
        edge = (contrast[:, None] * rays).sum(0) / maximum(contrast.sum(), 1e-6)
        return (
            self.edge_m_s2 * edge
            - self.homeostasis_m_s2
                * (transmittance.mean() - self.target_visibility)
                * self.radius_m
                * grad(sky_from)(zeros_like(observation.position))
        )

    def scaled(self, factor: float) -> Self:
        """
        Multiplies the angular reference radius by `factor` and divides
        both steering weights by `factor`, leaving dimensionless opacity and
        target visibility unchanged.
        """
        return tree_at(
            lambda projection: (
                projection.edge_m_s2, projection.homeostasis_m_s2, projection.radius_m
            ),
            self,
            (
                self.edge_m_s2 / factor,
                self.homeostasis_m_s2 / factor,
                self.radius_m * factor
            )
        )


@documented
class Quartic(InertialSpin):
    """
    The inertial spin under an alignment adding a quartic term to the
    quadratic one, so a neighbor's pull grows with the square of its
    difference in velocity, and a large turn crosses the flock as a front
    whose speed rises with its amplitude while small fluctuations stay
    damped.
    """

    friction: Positive = 0.08
    """
    The friction on the spin, which relaxes it at `friction / inertia_s`,
    calibrated at the three-dimensional spin inertia so spontaneous
    fluctuations stay overdamped while large turns propagate as solitons.
    """

    quartic: NonNegative = 35.0
    """
    The strength of the quartic term over the quadratic one, at a difference
    in velocity equal to the cruise speed.
    """

    def __call__(self, observation: Observation) -> Array:
        """
        Sums the differences in velocity with each neighbor, each weighted
        by the coupling and grown by the quartic term.
        """
        differences = observation.neighbors - observation.velocity
        growth = self.quartic * square(differences).sum(-1) / square(observation.cruise)
        return observation.weights * (1 + growth) @ differences


@documented
class Salient(Component):
    """
    The coupling weighting each neighbor by its motion salience over the
    window the radio's delayed velocities span, after the aligning of
    jackdaw and chimney swift flocks on neighbors whose motion changes
    most as a bird sees it, its weights normalized so the rates sum to the
    constant coupling's sum.

    The salience of a neighbor is the rate at which its line of sight turns
    over the window, times the forward weighting of the bearing at each
    end of it, and the drone's own velocity stands for its velocity at the
    window's start, since the radio carries no earlier state of the drone's
    own. A flock in which no neighbor's line of sight turns takes the
    constant coupling's rates.
    """

    alpha: NonNegative = 1.0
    """
    The power of the forward weighting, which gives a neighbor straight
    ahead one and a neighbor straight behind zero, and applies none at zero.
    """

    coupling_per_s: NonNegative = 0.904
    """
    The mean rate at which a drone aligns with its neighbors, in reciprocal
    seconds, the constant coupling's rate.
    """

    lag_s: Positive = 0.5
    """
    The length of the window, in seconds, by default the delay of the
    delayed heading.
    """

    def __call__(self, observation: Observation) -> Array:
        """
        Shares the constant coupling's sum of rates among the neighbors in
        proportion to their salience.
        """
        saliences = self.saliences(observation)
        total     = saliences.sum()
        return self.coupling_per_s * saliences.size * where(
            total > 0,
            saliences / maximum(total, finfo(total).tiny),
            1 / saliences.size
        )

    def saliences(self, observation: Observation) -> Array:
        """
        Computes each neighbor's salience, in radians per second.
        """
        velocity = unit(observation.velocity)
        before   = observation.offsets - self.lag_s * (
            (observation.neighbors + observation.delayed) / 2 - observation.velocity
        )
        now    = unit(observation.offsets)
        then   = unit(before)
        turned = arctan2(
            linalg.norm(cross(then, now), axis=-1),
            (then * now).sum(-1)
        )
        return turned / self.lag_s * (
            (1 + now @ velocity) / 2 * (1 + then @ velocity) / 2
        ) ** self.alpha

    def scaled(self, factor: float) -> Self:
        """
        Divides the rate by `factor`, as the constant coupling's is.
        """
        return tree_at(
            lambda coupling: coupling.coupling_per_s,
            self,
            self.coupling_per_s / factor
        )


@documented
class Vectorial(Noise):
    """
    The noise added to the neighbor sum before it is normalized, whose
    influence falls as local order rises.
    """

    amplitude: NonNegative = 4.1
    """
    The amplitude where the neighbors fly as one, in meters per second per
    root second.
    """

    floor: Positive = 0.3
    """
    The smallest length the mean neighbor heading divides by, near the length
    of the mean of a neighbor count of random headings.
    """

    def amplitudes(self, observation: Observation) -> tuple[Array, Array]:
        """
        Divides the amplitude by the length of the mean neighbor heading,
        leaving the force undriven.
        """
        order   = linalg.norm(unit(observation.neighbors).mean(0))
        command = self.amplitude / maximum(order, self.floor)
        return command, zeros_like(command)

    def scaled(self, factor: float) -> Self:
        """
        Divides the amplitude by the square root of `factor`, leaving the
        dimensionless order floor as it stands.
        """
        return tree_at(
            lambda vectorial: vectorial.amplitude,
            self,
            self.amplitude / factor**0.5
        )


@documented
class Weighted(Component):
    """
    The coupling decaying with distance even within a rank, after the
    interactions by physical distance that chimney swifts show.
    """

    coupling_per_s: NonNegative = 1.2
    """
    The rate at which a drone would align with a neighbor at no distance, in
    reciprocal seconds.
    """

    range_m: Positive = 20.0
    """
    The distance over which the rate falls by a factor of e, in meters.
    """

    def __call__(self, observation: Observation) -> Array:
        """
        Weights each neighbor by the decay of the rate over its distance.
        """
        return self.coupling_per_s * exp(-observation.distances / self.range_m)

    def scaled(self, factor: float) -> Self:
        """
        Divides the rate by `factor` and multiplies the decay range by it,
        as a flock magnified by `factor` at the same speed takes.
        """
        return tree_at(
            lambda weighted: (weighted.coupling_per_s, weighted.range_m),
            self,
            (self.coupling_per_s / factor, self.range_m * factor)
        )


@documented
class White(Noise):
    """
    One amplitude for every drone, entering as a Brownian increment on the
    command.
    """

    amplitude: NonNegative = 2.455
    """
    The amplitude, in meters per second per root second, at a starling's
    scale, by default `10 * sqrt(2 * T)` at 10 meters per second, the
    temperature `T` of 0.0301 being the relaxation rate `1 / 0.158` over
    the product of 12.13 and 17.31, the medians of the interaction range
    and of the coupling over the temperature inferred from starling flocks.
    """

    def amplitudes(self, observation: Observation) -> tuple[Array, Array]:
        """
        Drives every command at one amplitude, leaving the force undriven.
        """
        command = asarray(self.amplitude)
        return command, zeros_like(command)

    def scaled(self, factor: float) -> Self:
        """
        Divides the amplitude by the square root of `factor`, holding the
        flock's alignment against its noise as the coupling's rate falls
        by `factor`.
        """
        return tree_at(
            lambda white: white.amplitude,
            self,
            self.amplitude / sqrt(factor)
        )


@documented
class Zig(White, Zigzag):
    """
    The white noise on the command beside the zig of a starling flock
    model's waves of agitation, a push to one side across the heading and
    back that a drone starts once the roost turns it as hard as the zig
    would, or copies from the neighbors it hears zigging, each zigging
    neighbor setting it off within one zig with the chance `branching` over
    the neighbor count, the branching ratio of an excitable network.

    The noise state holds the countdown to the end of the refractory time
    after the zig in seconds, the side it pushes toward, one to the left of
    the heading and minus one to the right, and zero.
    """

    branching: NonNegative = 1.0
    """
    The mean number of drones each zig sets off among the neighbors hearing
    it, by default the critical branching ratio of an excitable network.
    """

    cue_s: NonNegative = 0.05
    """
    The time a drone takes to recognize a neighbor's zig, in seconds, at a
    starling's scale.
    """

    refractory_s: NonNegative = 1.0
    """
    The time after a zig during which the drone starts none, in seconds, at
    a starling's scale.
    """

    def __call__(self, observation: Observation) -> Array:
        """
        Pushes the drone across its heading by `accel_m_s2` toward its
        side for `side_s` and away from it for `back_s`, once the countdown
        enters the zig, and adds nothing through the wait and the refractory
        time around it.
        """
        countdown, side, _ = observation.force
        return where(
            self.zigging(countdown),
            self.push(self.refractory_s + self.back_s < countdown, side),
            0.0
        ) * left(observation.velocity)

    def excited(
        self,
        delay_s     : float,
        draw        : Array,
        observation : Observation,
        step_s      : float,
        turn        : Array
    ) -> Array:
        """
        Starts a resting drone's zig away from the rim once the roost's
        horizontal turn reaches `accel_m_s2`, after `reaction_s`, or else
        toward the side most of its zigging neighbors push where `draw`
        falls below the chance their zigs set it off within the step, after
        `reaction_s` and `cue_s` less the radio's `delay_s`, and otherwise
        counts the countdown down by `step_s`.
        """
        countdown, side, _ = observation.force
        start              = self.refractory_s + self.zig_s
        zigging            = observation.filled & self.zigging(observation.forces[:, 0])
        hazard             = branched(self.branching, zigging) / self.zig_s
        resting            = countdown <= 0
        walled             = resting & (linalg.norm(turn[:2]) >= self.accel_m_s2)
        return select(
            [walled, resting & ~walled & (draw < -expm1(-hazard * step_s))],
            [
                asarray(
                    [
                        start + self.reaction_s,
                        where(turn @ left(observation.velocity) >= 0, 1.0, -1.0),
                        0.0
                    ]
                ),
                asarray(
                    [
                        start + maximum(self.reaction_s + self.cue_s - delay_s, 0.0),
                        where(observation.forces[:, 1] @ zigging >= 0, 1.0, -1.0),
                        0.0
                    ]
                )
            ],
            asarray([maximum(countdown - step_s, 0.0), side, 0.0])
        )

    def scaled(self, factor: float) -> Self:
        """
        Multiplies the times by `factor`, divides the push by it, and the
        white noise's amplitude by its square root, as a flock magnified by
        `factor` at the same speed takes.
        """
        return tree_at(
            lambda zig: (
                zig.accel_m_s2, zig.back_s, zig.cue_s,
                zig.reaction_s, zig.refractory_s, zig.side_s
            ),
            super().scaled(factor),
            (
                self.accel_m_s2 / factor,
                self.back_s * factor,
                self.cue_s * factor,
                self.reaction_s * factor,
                self.refractory_s * factor,
                self.side_s * factor
            )
        )

    def zigging(self, countdown: Array) -> Array:
        """
        Tells whether a drone holding `countdown` is pushing to its side or
        back, the countdown having passed the wait and not yet reached the
        refractory time.
        """
        return (countdown > self.refractory_s) & (
            countdown <= self.refractory_s + self.zig_s
        )


def branched(branching: float, firing: Array) -> Array:
    """
    Sums the hazards of the firing neighbors over one firing. Each has
    chance `branching` over the table size, capped at certainty. With
    no firing neighbor the chance is zero even in a table of one, where
    multiplying an infinite hazard by zero would lose the drone's own cue.
    """
    count = firing.sum()
    return -count * log1p(-where(count > 0, minimum(branching / firing.size, 1.0), 0.0))


def downhill(observation: Observation) -> Array:
    """
    Computes the horizontal direction down the plane fitted, by least
    squares with an intercept, to the alertness each heard neighbor reports
    against its offset, a zero vector where fewer than three neighbors are
    heard or their offsets span no plane.
    """
    heard     = observation.filled[:, newaxis]
    count     = maximum(heard.sum(), 1)
    offsets   = where(heard, observation.offsets[:, :2], 0.0)
    centered  = where(heard, offsets - offsets.sum(0) / count, 0.0)
    alertness = where(heard[:, 0], observation.alarms[:, 1], 0.0)
    # Subtract a reading first so identical reports center to exact zeros.
    relative = where(heard[:, 0], alertness - alertness.max(), 0.0)
    deltas   = where(heard[:, 0], relative - relative.sum() / count, 0.0)
    spread   = centered.T @ centered
    planar   = (count >= 3) & (
        linalg.det(spread) > 1e-6 * trace(spread) ** 2
    )
    gradient = linalg.solve(where(planar, spread, eye(2)), centered.T @ deltas)
    return concat([where(planar, -gradient, 0.0), zeros(1)])


def left(velocity: Array) -> Array:
    """
    Turns the horizontal part of `velocity` a quarter turn to the left and
    divides it by its length.
    """
    return unit(cross(asarray([0.0, 0.0, 1.0]), velocity))
