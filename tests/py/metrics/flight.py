"""
Pins `Flight`, meaning that a flight repeats from its seed, that its batch
flies each seed as one flight alone would, the tables a recorded run saves,
the first drone's turn, one step moving a flock along its old velocities,
the replay ranking composites, and the helpers each statistic reads.
"""

from common.drones  import flock_of, short, still_air
from dataclasses    import replace
from emcee.autocorr import function_1d, integrated_time
from jax            import Array, jit
from jax.numpy      import array
from jax.random     import key, split
from numpy         import (
    allclose,
    arange,
    asarray,
    broadcast_to,
    clip,
    concat,
    cos,
    deg2rad,
    diag,
    diff,
    exp,
    full,
    histogram,
    isfinite,
    isnan,
    linalg,
    linspace,
    log,
    meshgrid,
    ndarray,
    ones,
    pi,
    sin,
    sort,
    sqrt,
    stack,
    where,
    zeros
)
from numpy.random           import default_rng
from numpy.testing          import assert_allclose, assert_array_equal
from pytest                 import CaptureFixture, FixtureRequest, MonkeyPatch, fixture, mark, param, raises
from scipy.signal           import lfilter
from scipy.spatial          import ConvexHull, KDTree, QhullError
from scipy.spatial.distance import pdist
from xarray                 import Dataset
from xarray.testing         import assert_allclose as assert_datasets_close

from thermur.controller.components import (
    Centered,
    Centroid,
    Consensus,
    Constant,
    Delayed,
    HardSphere,
    InertialSpin,
    Marginal,
    Overdamped,
    Persistent,
    Projection,
    Quartic,
    White
)
from thermur.controller.schemas import Composite, Escape, Flock, Inbox, Radio, Thermal, across
from thermur.environment.air    import Air
from thermur.environment.plant  import Plant
from thermur.environment.wrf    import WrfOutput
from thermur.metrics            import flight as flights
from thermur.metrics.flight     import (
    Flight,
    State,
    Turn,
    alpha_shape,
    alpha_simplices,
    clearance,
    correlated,
    crossed,
    directions,
    first_zero,
    flank_initiators,
    integrated,
    kept,
    mean_sky_visibility,
    nearer,
    opened,
    pair_counts,
    pooled,
    propagated,
    ranked_frame,
    ratio_on_border,
    response,
    stepped,
    turning_radius_cv,
    uniform_in_shape
)
from thermur.metrics.schemas   import Plan
from thermur.pipeline.settings import Settings

AIR   = still_air()
STILL = Composite(
    cohesion = Centroid(stiffness_per_s2=0.0),
    contact  = HardSphere(weight_m_s2=0.0),
    coupling = Constant(coupling_per_s=0.0),
    escape   = Escape(),
    heading  = Overdamped(),
    noise    = White(),
    plant    = Plant(),
    radio    = Radio(delay_s=0.0, loss=0.0),
    roost    = Centroid(stiffness_per_s2=0.0),
    speed    = Marginal(fixed=True),
    thermal  = Thermal()
)
"""
The composite whose command rate is zero on every flock, every drone hearing
each other at once.
"""

PUSHED = Composite(
    cohesion = Centroid(stiffness_per_s2=0.0),
    contact  = HardSphere(sphere_m=5.0, weight_m_s2=250.0),
    coupling = Constant(coupling_per_s=0.0),
    escape   = Escape(),
    heading  = InertialSpin(friction=1.0, inertia_s=0.02),
    noise    = White(amplitude=0.0),
    plant    = Plant(),
    radio    = Radio(delay_s=0.0, loss=0.0),
    roost    = Centroid(stiffness_per_s2=0.0),
    speed    = Marginal(amplitude=0.0),
    thermal  = Thermal()
)
"""
The composite under which two drones 3 m apart, inside each other's hard
sphere, push each other apart at 250 m/s^2, and the friction stops a spin
within one step of 0.02 s, with no noise, no alignment, and no roost.
"""

EAST = array([[10.0, 0.0, 0.0]] * 9)
"""
The velocities of nine drones flying east at 10 m/s.
"""

SPOTS = array([[1000.0, 1000.0 + 200.0 * row, 100.0] for row in range(9)])
"""
A line of nine drones 200 m apart across the course, inside the still air.
"""


@fixture(scope="module")
def composite() -> Composite:
    """
    Reads the default composite from the settings.
    """
    return Composite.from_settings(Settings())


@fixture(
    params = [
        param(
            120.0,
            id    = "two-minutes",
            marks = [mark.slow(100 * 120), mark.xdist_group("hundred-two-minutes")]
        ),
        param(
            300.0,
            id    = "five-minutes",
            marks = [mark.slow(100 * 300), mark.xdist_group("hundred-five-minutes")]
        )
    ],
    scope = "module"
)
def hundred(composite: Composite, request: FixtureRequest) -> Flight:
    """
    Flies the default plan at 100 drones under the default composite through
    the parametric threat's air, for the plan's two minutes and for the five
    the rules page reads.
    """
    return threatened(composite, 100, request.param)


@fixture(scope="module")
def thousand() -> Flight:
    """
    Flies the default plan at 1,000 drones through the parametric threat's
    air for the five minutes the rules page reads.
    """
    return launched(1000, 300.0)


@fixture(scope="module")
def flight(composite: Composite) -> Flight:
    """
    Flies the short plan under the default composite through still air.
    """
    return Flight.flown(AIR, composite, short())


class Drawn(White):
    """
    White noise holding as its force the uniform draw each step reads.
    """

    def excited(self, draw: Array, **_: object) -> Array:
        """
        Holds `draw` east as the force.
        """
        return array([1.0, 0.0, 0.0]) * draw


@fixture
def front() -> Air:
    """
    Holds a front one meter east of the origin. Each point warms by 10 K
    each second and the air a meter east starts a kelvin warmer, its excess
    reading the warmth past 273 K.
    """
    return Air.from_dataset(
        Dataset(
            {
                "excess"      : (Air.axes, [[[[0.0, 1.0]]], [[[20.0, 21.0]]]]),
                "front"       : ("west_east", [1.0, 0.0]),
                "temperature" : (Air.axes, [[[[273.0, 274.0]]], [[[293.0, 294.0]]]])
            },
            coords = {
                "Time"        : [0.0, 2.0],
                "height"      : [0.0],
                "south_north" : [0.0],
                "west_east"   : [0.0, 1.0]
            }
        )
    )


def gridded(*axes: object) -> ndarray:
    """
    Lays a point at every combination of the three `axes`' values, one row
    per point.
    """
    return stack(meshgrid(*axes), -1).reshape(-1, 3)


def laid(
    positions  : object,
    velocities : object,
    commands   : object = None,
    **changes  : object
) -> Flight:
    """
    Lays a flight out by hand under the default composite, broadcasting
    `positions`, `velocities`, and `commands`, each per drone or per frame
    and drone, across every seed and frame of the short plan carrying
    `changes`, each drone commanding its velocity where `commands` is
    `None`.
    """
    plan  = short(**changes)
    shape = (plan.seeds, plan.frames, asarray(positions).shape[-2], 3)
    return Flight(
        composite = Composite.from_settings(Settings()),
        frames    = flock_of(
            broadcast_to(positions, shape),
            broadcast_to(velocities, shape),
            None if commands is None else broadcast_to(commands, shape)
        ),
        plan = plan
    )


def launched(drones: int, duration_s: float) -> Flight:
    """
    Flies the default plan at `drones` for `duration_s` through the
    parametric threat's air under the composite that plan's settings build,
    whose roost band sits at the plan's launch height.
    """
    settings = Settings(
        plan = Settings().plan.changed(drones=drones, duration_s=duration_s)
    )
    return Flight.flown(
        WrfOutput.from_settings(settings).air,
        Composite.from_settings(settings),
        settings.plan
    )


def pushed(flock: Flock) -> Array:
    """
    Steps a flock laid out by hand once under `PUSHED` through still air,
    from where it stands and under no Brownian increment, reading each
    drone's command at the step's end.
    """
    still = zeros(flock.positions.shape)
    return stepped(
        air       = AIR,
        composite = PUSHED,
        flock     = flock,
        inbox     = Inbox.from_broadcast(flock, PUSHED.radio, flock),
        key       = key(0),
        path      = lambda *_: (still, still),
        plan      = Plan(drones=len(flock.positions)),
        t         = array(0.0)
    ).commands


def test_a_batched_border_search_agrees_with_every_triangle(monkeypatch: MonkeyPatch):
    """
    Asserts that limiting a batch to three points preserves the exact mask
    from every face, even when a long face reaches much farther from its
    center than the others.
    """
    draws       = default_rng(101)
    surface     = draws.normal(size=(19, 3, 3))
    surface[0] *= 20
    points      = draws.normal(size=(35, 3))
    distances   = sort(draws.uniform(0, 2, size=(len(points), 7)), axis=-1)
    expected    = stack(
        [
            clearance(
                points,
                broadcast_to(face, (len(points), 3, 3))
            ) for face in surface
        ]
    ).min(0)
    monkeypatch.setattr(flights, "FACE_PAIRS", 3 * len(surface))

    assert_array_equal(
        nearer(distances, points, surface),
        distances < expected[:, None]
    )


def test_a_closest_point_can_lie_on_a_face_an_edge_or_a_corner():
    """
    Asserts that a triangle's plane sets the distance only over its face,
    while a point across the hypotenuse or past the origin reads the
    distance to that segment or corner.
    """
    triangle = asarray([[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]])
    points   = asarray([[0.5, 0.5, 1.], [2., 2., 0.], [-3., -4., 0.]])

    assert_allclose(clearance(points, stack([triangle] * 3)), [1., sqrt(2), 5.])


def test_a_cloud_lying_wholly_on_its_border_reads_no_border_density():
    """
    Asserts that five drones in general position, each a corner of the
    α-shape, read `nan` for their border density, which leaves no inside to
    divide by.
    """
    cloud = array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0]
        ]
    )

    assert isnan(ratio_on_border(asarray(cloud), 10.0, ones(5)))


def test_a_cloud_on_its_axes_reads_its_longest_axis_over_its_thinnest():
    """
    Asserts that drones in pairs on each axis at 30, 20, and 10 m from the
    center read an aspect ratio of three, the longest axis over the thinnest
    rather than over the middle one.
    """
    spots  = concat([diag([30.0, 20.0, 10.0]), -diag([30.0, 20.0, 10.0])] * 2)
    flight = laid(spots, [10.0, 0.0, 0.0])

    assert_allclose(flight.aspect_ratio, 3.0, rtol=1e-5)
    assert_allclose(flight.middle_aspect_ratio, 2.0, rtol=1e-5)
    assert_allclose(flight.group_speed_m_s, 10.0)


def test_a_curve_integrates_over_the_window_emcee_takes():
    """
    Asserts that a curve falling from one to a half and then to zero reads
    one plus twice the half, two steps, a curve holding at one, whose window
    never closes, reads its last lag, and a series of 4,096 values each half
    the last plus noise reads from its own autocorrelation the time emcee's
    `integrated_time` reads from the series.
    """
    series = lfilter([1.0], [1.0, -0.5], default_rng(0).normal(size=4096))

    assert_allclose(integrated(asarray([1.0, 0.5, *zeros(20)]), 0.1), 0.2)
    assert_allclose(integrated(ones(4), 0.1), 0.7)
    assert_allclose(integrated(function_1d(series), 1.0), integrated_time(series)[0])


@mark.parametrize(
    ("rate_deg_s", "starts"),
    [param(1.0, 0.0, id="below-the-rate"), param(4.0, 1.0, id="past-the-rate")]
)
def test_a_flock_whose_heading_turns_partway_reads_one_start_a_second(
    rate_deg_s : float,
    starts     : float
):
    """
    Asserts that a flock flying straight, then turning after 1.3 s at
    `rate_deg_s`, reads one start of a spontaneous turn over the second
    of settled frames where the rate passes `turning_deg_s` of 2, and none
    where it stays below.
    """
    turned = deg2rad(rate_deg_s) * 0.1 * clip(arange(20) - 12, 0, None)
    flight = laid(
        positions  = stack([10.0 * arange(12), zeros(12), zeros(12)], -1),
        velocities = 10.0 * stack([cos(turned), sin(turned), zeros(20)], -1)[:, None]
    )

    assert_allclose(flight.turn_rate_per_s, starts)


@mark.parametrize("steps", [1, 2])
def test_a_delayed_heading_flies_otherwise_than_one_a_step_shorter(
    composite : Composite,
    steps     : int
):
    """
    Asserts that the delayed heading at a lag of `steps` integrator steps
    reads each neighbor's velocity that many steps old, so its flight
    leaves the one flown from the same seed at a lag one step shorter, the
    overdamped heading standing for a lag of none.

    Each flight couples at the starling's rate rather than the slower one
    the launch scales it to, so the step of lag between them shows within
    the short flight.
    """
    plan     = short()
    shorter  = Delayed(lag_s=(steps - 1) * plan.step_s) if steps > 1 else Overdamped()
    starling = replace(composite, coupling=Constant())

    assert not allclose(
        Flight.flown(
            AIR,
            replace(starling, heading=Delayed(lag_s=steps * plan.step_s)),
            plan
        ).frames.velocities,
        Flight.flown(AIR, replace(starling, heading=shorter), plan).frames.velocities,
        atol = 1e-3
    )


@mark.slow
def test_a_flight_of_100_drones_holds_the_roost_s_height(hundred: Flight):
    """
    Asserts that a flight of 100 drones holds them within 10 m of the
    roost's height on the mean over its settled frames and its seeds, where
    a plant bounding a descent tighter than a climb lifts the flock some 60
    m above that height in two minutes.
    """
    assert_allclose(
        asarray(hundred.settled.positions)[..., 2].mean(),
        hundred.plan.height_m,
        atol = 10.0
    )


@mark.slow
def test_a_flight_of_100_drones_keeps_a_starling_flock_s_shape(hundred: Flight):
    """
    Asserts that the largest group of a flight of 100 drones, averaged over
    the frames `Plan.shape_every_s` apart through two minutes and through
    five and over the seeds, holds its longest axis within 4.02 to 6.94
    times its thinnest, the span of the starling flocks the starling model
    is checked against, through two minutes, and below 6.94 through five,
    where 100 drones, fewer than the smallest of those flocks, read 3.63.

    The middle axis goes unchecked, since that ratio rises with flock size
    in the starling model's flocks, a dependence the Rome flocks behind the
    span do not show, whereas the longest ratio depends on size in neither.
    The mean over time and seeds is what the span bounds, since the model's
    flocks report their shape as a mean over time, and one frame's shape
    stretches and folds as the flock turns at the roost's rim.
    """
    longest = hundred.group_aspect_ratios.mean(0)[2]

    assert longest <= 6.94
    assert hundred.plan.duration_s > 120.0 or longest >= 4.02


@mark.slow
@mark.parametrize(
    ("drones", "duration_s"),
    [
        param(448, 120.0, id="448-for-two-minutes", marks=mark.slow(448 * 120)),
        param(448, 300.0, id="448-for-five-minutes", marks=mark.slow(448 * 300)),
        param(1000, 120.0, id="1000-for-two-minutes", marks=mark.slow(1000 * 120))
    ]
)
def test_a_larger_flight_keeps_a_starling_flock_s_shape(
    composite  : Composite,
    drones     : int,
    duration_s : float
):
    """
    Asserts that a flight of 448 drones, the smallest of the starling flocks
    the span is read from, and one of 1000 hold the largest group's longest
    axis within 4.02 to 6.94 times its thinnest, averaged as at 100 drones.
    """
    flight = threatened(composite, drones, duration_s)

    assert 4.02 <= flight.group_aspect_ratios.mean(0)[2] <= 6.94


@mark.slow
def test_a_flight_of_100_drones_sets_off_zigs(hundred: Flight):
    """
    Asserts that some drone of a flight of 100 drones after two minutes and
    after five holds a zig's countdown at some kept frame, so the roost's
    turn and the neighbors' zigs reach the noise slot's state in flight.
    """
    assert (asarray(hundred.frames.forces)[..., 0] > 0).any()


@mark.slow
def test_a_flight_of_100_drones_keeps_the_outdoor_drone_flock_s_spacing(
    hundred: Flight
):
    """
    Asserts that a flight of 100 drones after two minutes and after five
    keeps its drones 12 to 30 m from their nearest neighbors on the mean,
    the spacing the outdoor drone flock kept.
    """
    assert 12.0 <= float(hundred.spacing_m.mean()) <= 30.0


@mark.slow
def test_a_flight_of_100_drones_keeps_every_drone_over_the_roost(hundred: Flight):
    """
    Asserts that every drone of a flight of 100 drones through two minutes
    and through five sits within the roost's radius of its center and above
    the ground at every kept frame.
    """
    roost = Settings().roost
    spots = asarray(hundred.frames.positions)

    assert (
        linalg.norm(spots[..., :2] - asarray(roost.center_m), axis=-1) <= roost.radius_m
    ).all()
    assert (spots[..., 2] >= 0).all()


@mark.slow(1000 * 300)
@mark.xdist_group("thousand")
def test_a_flight_of_1000_drones_keeps_every_drone_over_the_roost(thousand: Flight):
    """
    Asserts that every drone of a flight of 1,000 drones through five
    minutes sits within the roost's radius of its center and above the
    ground at every kept frame.
    """
    roost = Settings().roost
    spots = asarray(thousand.frames.positions)

    assert (
        linalg.norm(spots[..., :2] - asarray(roost.center_m), axis=-1) <= roost.radius_m
    ).all()
    assert (spots[..., 2] >= 0).all()


def test_a_drone_points_at_each_neighbor_by_rank():
    """
    Asserts that four drones on a line at 0, 1, 3, and 7 m point a unit
    vector to their nearest neighbor, along the line toward it, and to their
    second nearest.
    """
    found, distances = directions(
        stack([array([0.0, 1.0, 3.0, 7.0]), zeros(4), zeros(4)], -1),
        2
    )

    assert_allclose(distances[:, 0], [1.0, 1.0, 2.0, 4.0])
    assert_allclose(found[:, 0, 0], [1.0, -1.0, -1.0, -1.0])
    assert_allclose(found[:, 1, 0], [1.0, 1.0, -1.0, -1.0])
    assert_allclose(linalg.norm(found, axis=-1), 1.0)


def test_a_firing_after_a_quiet_frame_starts_a_separate_pulse():
    """
    Asserts that three separate pulses cannot pass for one steady wave.
    """
    clouds         = zeros((5, 3, 3))
    clouds[..., 0] = [0.0, 1.0, 2.0]
    firing         = zeros((5, 3), dtype=bool)
    firing[::2]    = diag([True, True, True])

    assert isnan(propagated(clouds, firing, 1.0)).all()


def test_a_field_only_the_host_reads_compiles_nothing(
    composite   : Composite,
    monkeypatch : MonkeyPatch
):
    """
    Asserts that changing the seed and every field only a statistic or a
    setting reads flies on the compiled launch and scan, and that the flight
    keeps the changed plan.
    """
    plan   = short(drones=43)
    traces = []

    def launched(*args: object) -> State:
        """
        Counts traces at launch.
        """
        traces.append("launch")
        return opened(*args)

    def scanned(**kwargs: object) -> tuple[State, Flock]:
        """
        Counts traces of the scan.
        """
        traces.append("scan")
        return kept(**kwargs)

    monkeypatch.setattr(flights, "opened", launched)
    monkeypatch.setattr(flights, "kept", scanned)
    Flight.flown(AIR, composite, plan)
    changed = plan.changed(
        airspeeds_m_s    = (6.0, 16.0),
        seed             = 1,
        settled_s        = 0.6,
        shape_every_s    = 0.7,
        turning_deg_s    = 3.0,
        turning_window_s = 0.6
    )
    assert Flight.flown(AIR, composite, changed).plan == changed
    assert traces == ["launch", "scan"]


def test_a_flight_holds_every_command_within_the_plant_s_speed_bounds():
    """
    Asserts that noise strong enough to carry a command past the plant's
    speed bounds within a step leaves every command at every kept frame
    within them, some at a bound, so the command stops at the speed the
    plant can fly rather than integrating past it.
    """
    plant    = Plant()
    commands = Flight.flown(
        AIR,
        replace(STILL, heading=Consensus(), noise=White(amplitude=30.0)),
        short(turn_deg=0.0)
    ).frames.commands
    assert (linalg.norm(commands[..., :2], axis=-1) <= plant.level_m_s + 1e-4).all()
    assert (commands[..., 2] <= plant.climb_m_s + 1e-4).all()
    assert (commands[..., 2] >= -plant.descent_m_s - 1e-4).all()
    assert allclose(abs(commands[..., 2]).max(), plant.climb_m_s)


def test_a_flight_in_several_chunks_matches_one_in_a_single_chunk(
    composite   : Composite,
    flight      : Flight,
    monkeypatch : MonkeyPatch
):
    """
    Asserts that a flight resumed across chunks of six frames, the last
    shorter, holds the frames a flight in one chunk holds.
    """
    plan = short()
    monkeypatch.setattr(flights, "CHUNK_S", 6 * plan.frame_s)

    chunked = Flight.flown(AIR, composite, plan)

    assert_allclose(chunked.frames.positions, flight.frames.positions, atol=1e-3)
    assert_allclose(chunked.frames.velocities, flight.frames.velocities, atol=1e-4)


@mark.parametrize("speed_m_s", [10.0, 20.0, 40.0])
def test_a_turn_spreading_from_the_center_reads_a_speed_in_proportion(speed_m_s: float):
    """
    Asserts that a lattice of 729 drones 10 m apart, each turning a quarter
    circle once a turn spreading at `speed_m_s` from its center reaches
    it, reads a crossing speed in a fixed proportion to `speed_m_s`, the
    cube root of 4π/3 the sphere's volume adds, times the cube root of the
    lattice's density over the α-shape's, which counts the drones on its
    faces inside its volume.
    """
    steps  = 10.0 * arange(-4, 5)
    cloud  = gridded(steps, steps, steps)
    starts = 5.0 + linalg.norm(cloud, axis=1) / speed_m_s
    angle  = pi / 2 / (1 + exp(-(0.1 * arange(200)[:, None] - starts) / 0.2))

    assert_allclose(
        crossed(
            clouds     = broadcast_to(cloud, (200, *cloud.shape)),
            frame_s    = 0.1,
            reach_m    = 15.0,
            velocities = 10.0 * stack([cos(angle), sin(angle), zeros(angle.shape)], -1),
            window     = 20
        ),
        speed_m_s * (4 * pi / 3 * 512 / 729) ** (1 / 3),
        rtol = 0.05
    )


def test_a_flight_reads_each_extreme_by_seed_at_the_time_of_each_frame(front: Air):
    """
    Asserts that one launch at the origin and one on the front read the
    hottest air of the last frame and their own distances to the front.
    """
    positions             = zeros((2, short().frames, 12, 3))
    positions[1, :, :, 0] = 1.0
    flight                = laid(positions, [10.0, 0.0, 0.0])

    exposure = flight.exposure(front)

    assert_allclose(exposure.hottest_k, [293.0, 294.0])
    assert_allclose(exposure.closest_m, [1.0, 0.0])
    missing = replace(
        front,
        channels = front.channels.at[front.names.index("front")].set(1e30)
    )
    assert isnan(flight.exposure(missing).closest_m).all()


def test_a_flight_repeats_from_its_seed_and_differs_across_seeds(
    composite : Composite,
    flight    : Flight
):
    """
    Asserts that flying one plan again keeps every frame, that each seed
    of the batch flies a flock of its own, and that another `seed` flies
    another batch.
    """
    again   = Flight.flown(AIR, composite, short())
    another = Flight.flown(AIR, composite, short(seed=1))

    assert_array_equal(again.frames.positions, flight.frames.positions)
    assert (flight.frames.positions[0] != flight.frames.positions[1]).any()
    assert (another.frames.positions != flight.frames.positions).any()


def test_a_flock_turning_at_once_reads_no_crossing_speed():
    """
    Asserts that a lattice whose drones all turn together, so no drone leads
    another, reads `nan` for the speed of its turn.
    """
    steps = 10.0 * arange(-2, 3)
    cloud = gridded(steps, steps, steps)
    angle = pi / 2 / (1 + exp(-(0.1 * arange(200) - 10.0) / 0.2))
    flown = stack([cos(angle), sin(angle), zeros(angle.shape)], -1)

    assert isnan(
        crossed(
            clouds     = broadcast_to(cloud, (200, *cloud.shape)),
            frame_s    = 0.1,
            reach_m    = 15.0,
            velocities = 10.0 * broadcast_to(flown[:, None], (200, len(cloud), 3)),
            window     = 20
        )
    )


def test_a_front_at_the_opposite_corner_keeps_the_rounded_diagonal(front: Air):
    """
    Asserts that the grid diagonal stays a measured distance when it rounds
    upward in single precision.
    """
    values = zeros((len(front.names), 1, 1, 2, 6), dtype="float32")
    values[front.names.index("front"), 0, 0, 1, 5] = sqrt(40**2 + 200**2)
    grid   = replace(front, channels=array(values), spacing=(1.0, 1.0, 40.0, 40.0))
    flight = laid([[200.0, 40.0, 0.0]], [10.0, 0.0, 0.0])

    assert_allclose(flight.exposure(grid).closest_m, sqrt(40**2 + 200**2))


def test_a_front_reads_the_nearest_initiator_and_needs_three_distinct_times():
    """
    Asserts that two simultaneous starts at opposite ends give one outward
    speed even when drones move after the first firing. Two arrival times
    alone give no fit.
    """
    clouds          = zeros((3, 4, 3))
    clouds[0, :, 0] = [0.0, 1.0, 8.0, 10.0]
    firing          = asarray(
        [
            [True, False, False, True],
            [False, True, False, False],
            [False, False, True, False]
        ]
    )

    assert_allclose(propagated(clouds, firing, 0.1), [10.0, 1.0])
    assert isnan(propagated(clouds[:2], firing[:2], 0.1)).all()


def test_a_group_in_one_line_or_without_volume_has_no_readable_ranks():
    """
    Asserts that a collinear group and a lattice whose kept tetrahedra all
    lie flat contribute no ranks in either the group or its null.
    """
    for cloud in (
        stack([arange(8), zeros(8), zeros(8)], axis=-1),
        gridded(*[[0., 1., 2.]] * 3)
    ):
        _, mask, _ = ranked_frame(cloud, 2, default_rng(0), (False, True), ones(3), 0.8)

        assert not mask.any()


def test_a_group_no_larger_than_the_neighbor_count_reads_no_anisotropy():
    """
    Asserts that a flock of seven drones, no more than the plan's seven
    neighbors, leaves every frame unread, so the anisotropy and the cosine
    read `nan`.
    """
    spots = stack([10.0 * arange(7), zeros(7), zeros(7)], -1)

    for read in laid(spots, [10.0, 0.0, 0.0]).anisotropy():
        assert isnan(read).all()


def test_a_lattice_s_border_is_as_dense_as_its_inside():
    """
    Asserts that a regular lattice, every drone a step from its nearest
    neighbor, reads a border density equal to its inside's, and a cloud
    whose inside sits at half the step reads its border sparser.
    """
    lattice = gridded(*[linspace(0.0, 4.0, 5)] * 3)
    inside  = (abs(lattice - 2.0) < 2.0).all(-1)

    assert_allclose(ratio_on_border(lattice, 1.5, ones(len(lattice))), 1.0)
    assert ratio_on_border(lattice, 1.5, where(inside, 0.5, 1.0)) < 1.0


def test_a_lattice_s_outer_shell_sits_nearer_the_border_than_its_neighbors():
    """
    Asserts that in a lattice a meter apart and five drones across, only the
    center drone's nearest neighbor sits nearer than the α-shape's border,
    the layer in from each face being a meter from it, no farther than that
    neighbor.
    """
    lattice = stack(meshgrid(*[linspace(0.0, 4.0, 5)] * 3), -1).reshape(-1, 3)

    _, mask, _ = ranked_frame(lattice, 1, default_rng(0), (False,), ones(3), 1.5)

    assert_array_equal(mask[0, :, 0], (lattice == 2.0).all(-1))


@mark.parametrize("precision", ["float32", "float64"])
def test_a_rank_is_excluded_on_the_border_or_outside_the_shape(precision: str):
    """
    Asserts that a cube's center counts none of its corners and that a
    connected string outside every retained tetrahedron counts no ranks.
    """
    cube = gridded(*[[-1.0, 1.0]] * 3)
    for cloud, reach, count in (
        (concat([cube, zeros((1, 3))]), 3., 7),
        (concat([cube, [[2.7, 1., 1.], [3.7, 1., 1.], [3.8, 1., 1.]]]), 2.1, 2)
    ):
        _, mask, _ = ranked_frame(
            cloud.astype(precision),
            count,
            default_rng(0),
            (False,),
            ones(3),
            reach
        )

        assert not mask.any()


def test_a_lattice_stretched_along_the_motion_leaves_the_motion_off_the_eigenvector():
    """
    Asserts that a lattice 1 m apart along the motion and 10 m across it,
    whose nearest neighbors lie along the motion, reads a squared cosine
    of one and a squared projection of zero at the nearest rank, and that
    points drawn uniformly inside its α-shape read a squared cosine under
    a half, that the same draw repeats under one seed and differs under
    another, and that ranks past the second, each neighbor no nearer than
    the border, read `nan`.
    """
    lattice = stack(
        meshgrid(
            linspace(0.0, 5.0, 6),
            linspace(0.0, 30.0, 4),
            linspace(0.0, 30.0, 4),
            indexing = "ij"
        ),
        -1
    ).reshape(-1, 3)
    flight             = laid(lattice, [10.0, 0.0, 0.0], shape_every_s=0.1)
    anisotropy, cosine = flight.anisotropy()
    null               = flight.anisotropy(uniform=True)

    assert anisotropy.shape == cosine.shape == (
        flight.plan.seeds, flight.plan.neighbors
    )
    assert_allclose(anisotropy[:, 0], 0.0, atol=1e-9)
    assert_allclose(cosine[:, 0], 1.0)
    assert isnan(anisotropy[:, 2:]).all()
    assert isnan(cosine[:, 2:]).all()
    assert (null[1][:, 0] < 0.5).all()
    assert_array_equal(null[1], flight.anisotropy(uniform=True)[1])
    assert (
        laid(
            positions     = lattice,
            seed          = 1,
            shape_every_s = 0.1,
            velocities    = [10.0, 0.0, 0.0]
        ).anisotropy(uniform=True)[1][:, 0]
        != null[1][:, 0]
    ).any()


def test_a_long_box_reads_its_border_denser_by_the_cube_of_the_spacings():
    """
    Asserts that drones on the corners of a box 100 m long and 10 m across,
    each 10 m from its nearest corner, around four drones on its axis 20 m
    apart, read a border density eight times the inside's from each drone's
    nearest neighbor rather than its farthest, under an α-shape reaching far
    enough to keep every tetrahedron, so its border is the box's hull.
    """
    corners = gridded([0.0, 100.0], [0.0, 10.0], [0.0, 10.0])
    axis    = stack([20.0 * arange(1, 5), full(4, 5.0), full(4, 5.0)], -1)

    assert_allclose(
        laid(concat([corners, axis]), [10.0, 0.0, 0.0], spacing_m=1e3).border_density,
        8.0,
        rtol = 1e-5
    )


def test_a_long_speed_measurement_reports_completed_frames_by_seed(
    capsys      : CaptureFixture[str],
    monkeypatch : MonkeyPatch
):
    """
    Asserts that each frame's completion is reported only after its
    correlation is read, and that the reporting interval leaves every value
    and the quiet output of a short run alone.
    """
    plan   = short(shape_every_s=0.1)
    shape  = (plan.seeds, plan.frames, plan.drones, 3)
    draws  = default_rng(0)
    flight = laid(draws.normal(size=shape), draws.normal(size=shape), shape_every_s=0.1)
    total  = len(plan.shape_frames)
    assert 2 < total <= flights.RANK_BATCH
    baseline = flight.speed_correlation
    assert baseline.sizes["seed"] == plan.seeds
    assert capsys.readouterr().out == ""
    completed = []
    read      = flights.correlated

    def watched(
        cloud  : ndarray,
        shares : ndarray,
        speeds : ndarray
    ) -> tuple[ndarray, float, float]:
        """
        Checks the number of progress lines visible at each new frame.
        """
        assert len(capsys.readouterr().out.splitlines()) == int(bool(completed))
        result = read(cloud, shares, speeds)
        completed.append(result)
        return result

    monkeypatch.setattr(flights, "RANK_BATCH", 1)
    monkeypatch.setattr(flights, "correlated", watched)
    assert flight.speed_correlation.identical(baseline)
    assert len(completed) == plan.seeds * total
    assert capsys.readouterr().out.strip() == (
        f"seed 2/2, {total}/{total} frames correlated"
    )


def test_a_neighbor_beyond_the_face_is_excluded_even_near_its_center():
    """
    Asserts that two neighbors 40 cm apart and 10 cm from the top face of a
    cube lie too near that face, even far from all its corners.
    """
    cube       = gridded(*[[-1.0, 1.0]] * 3)
    cloud      = concat([cube, [[-0.2, 0.0, 0.9], [0.2, 0.0, 0.9]]])
    _, mask, _ = ranked_frame(cloud, 1, default_rng(0), (False,), ones(3), 45.0)

    assert not mask.any()


def test_a_persistent_force_leaves_zero_in_flight(composite: Composite):
    """
    Asserts that a flight under the persistent force holds a nonzero force
    on some drone at some kept frame, so each step advances the force the
    step before it left rather than the one it started from.
    """
    assert (
        asarray(
            Flight.flown(
                AIR,
                replace(composite, noise=Persistent()),
                short()
            ).frames.forces
        ) != 0
    ).any()


def test_a_pooled_matrix_reads_a_climbing_frame_in_axes_of_unit_length():
    """
    Asserts that a frame climbing at 45 degrees, four of its sixteen
    neighbors along its motion and the rest across it, reads a projection
    of one and a squared cosine of a quarter, its axes across the motion of
    unit length rather than shrunk by the climb.
    """
    motion = array([1.0, 0.0, 1.0]) / sqrt(2)
    across = array([0.0, 1.0, 0.0])
    above  = array([-1.0, 0.0, 1.0]) / sqrt(2)
    found  = stack([motion, -motion] * 2 + [across, -across, above, -above] * 3)

    anisotropy, cosine = pooled([(found[:, None], ones((16, 1), bool), motion)], (1,))

    assert_allclose(anisotropy, [1.0], atol=1e-9)
    assert_allclose(cosine, [0.25], atol=1e-9)


def test_a_pooled_matrix_reads_each_frame_in_the_axes_moving_with_its_motion():
    """
    Asserts that two frames whose neighbors lie across their own motion,
    one flying east and one north, read a projection of one and a cosine of
    zero pooled together, rather than the half the world axes smear them to,
    that a frame of neighbors along the motion the mask leaves out changes
    neither, and that a rank whose every neighbor the mask leaves out reads
    `nan`.
    """
    east = array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
    north = array(
        [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]
    )
    along   = array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]] * 4)
    kept    = ones((4, 1), bool)
    motions = array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])

    anisotropy, cosine = pooled(
        [
            (east[:, None], kept, motions[0]),
            (north[:, None], kept, motions[1]),
            (along[:, None], zeros((8, 1), bool), motions[2]),
            (east[:, None], kept, zeros(3))
        ],
        (1,)
    )
    unread = pooled([(east[:, None], zeros((4, 1), bool), motions[0])], (1,))

    assert_allclose(anisotropy, [1.0], atol=1e-9)
    assert_allclose(cosine, [0.0], atol=1e-9)
    assert isnan(unread[0]).all()
    assert isnan(unread[1]).all()


def test_a_pooled_matrix_reads_the_motion_off_its_smallest_eigenvector():
    """
    Asserts that neighbors in the plane across a motion along z read its
    projection on the smallest eigenvector as one and their cosine as zero,
    and neighbors in the plane holding the motion read a projection of zero
    and a squared cosine of a half.
    """
    across_z = array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]
    )
    along_z = array(
        [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]
    )
    anisotropy, cosine = pooled(
        [(stack([across_z, along_z], 1), ones((4, 2), bool), array([0., 0., 1.]))] * 3,
        (2,)
    )

    assert_allclose(anisotropy, [1.0, 0.0], atol=1e-9)
    assert_allclose(cosine, [0.0, 0.5], atol=1e-9)


def test_a_push_across_the_command_keeps_each_drone_s_speed():
    """
    Asserts that two drones a contact pushes apart across their command keep
    the 10 m/s they commanded, the speed being the stepped command's part
    along the heading rather than its length of `sqrt(10^2 + 5^2)`.
    """
    commands = pushed(flock_of(SPOTS.at[1, 1].set(SPOTS[0, 1] + 3.0), EAST))

    assert_allclose(linalg.norm(commands[:2], axis=-1), 10.0, rtol=1e-5)
    assert abs(commands[1, 1]) > 1.0


def test_a_recording_keeps_evenly_spaced_drones_and_counts_every_drone():
    """
    Asserts that a recording of the first seed keeps every second drone of
    four once a second, while its counts, radius, and mean east position
    read all four at every frame.
    """
    positions          = zeros((2, short().frames, 4, 3))
    positions[..., 0]  = [0.0, 2.0, 4.0, 6.0]
    positions[1]       = 100.0
    alarms             = zeros(positions.shape)
    alarms[0, :, :, 0] = [0, 1, 2, 3]
    flight             = laid(positions, [10.0, 0.0, 0.0])
    flight             = replace(flight, frames=replace(flight.frames, alarms=alarms))

    found = flight.recording(drones=2)

    assert_allclose(found.track_s, [1.0, 2.0])
    assert_allclose(found.track_m.sel(axis=0), [[0.0, 4.0]] * 2)
    assert_array_equal(found.track_state, [[0, 2]] * 2)
    assert_array_equal(found.alarmed, [1] * short().frames)
    assert_array_equal(found.firing, [1] * short().frames)
    assert_allclose(found.center_x_m, 3.0)
    assert_allclose(found.radius_m, sqrt(5))


def test_a_relaxing_mode_over_a_static_deformation_peaks_in_the_lowest_bin():
    """
    Asserts that a line of drones whose velocities across the course hold
    a static deformation five times the size of a fluctuation relaxing
    with no wave reads its spectral peak at the lowest frequency the flight
    resolves, since the deformation is the mode's time mean and leaves the
    zero bin once that mean is removed.
    """
    spots  = stack([10.0 * arange(12), zeros(12), zeros(12)], -1)
    along  = spots[:, 0] - spots[:, 0].mean()
    wave   = 2 * pi * along / (4 * along.std())
    swing  = 5 * cos(wave) + exp(-arange(20)[:, None] / 3) * sin(wave)
    flight = laid(
        positions  = spots,
        velocities = stack([full(swing.shape, 10.0), swing, zeros(swing.shape)], -1)
    )

    assert_allclose(
        flight.spectral_peak_hz,
        1 / (flight.settled.velocities.shape[1] * flight.plan.frame_s),
        rtol = 1e-5
    )


def test_a_replay_ranks_every_composite_it_is_given(
    composite : Composite,
    flight    : Flight
):
    """
    Asserts that replaying the frames gives one drift a frame but the last,
    and one log-likelihood and one coefficient for each composite named.
    """
    ranked = flight.likelihoods(AIR, {"one": composite, "two": composite})

    assert flight.drifts(AIR, composite).shape == (2, 19, 12, 3)
    assert list(ranked.model.values) == ["one", "two"]
    assert isfinite(ranked.log_likelihood).all()
    assert_allclose(ranked.log_likelihood[0], ranked.log_likelihood[1])


def test_a_replay_reads_the_likelihood_of_its_residual_across_each_command():
    """
    Asserts that a flight whose drones command a swing of one meter per
    second across the course and back each frame, replayed through a
    composite whose drift is zero, reads the log-likelihood of a Gaussian
    in the plane across each command, its variance per axis half the mean
    squared residual, whatever the velocities the drones reach.
    """
    swing  = 10.0 * stack([ones(20), arange(20) % 2 / 10.0, zeros(20)], -1)[:, None]
    flight = laid(
        positions  = stack([10.0 * arange(12), zeros(12), zeros(12)], -1),
        commands   = swing,
        velocities = [10.0, 0.0, 0.0]
    )
    rates = asarray(
        across(
            diff(flight.frames.commands, axis=1) / 0.1,
            flight.frames.commands[:, :-1]
        )
    )

    assert_allclose(
        flight.likelihoods(AIR, {"still": STILL}).log_likelihood,
        [-(log(pi * (rates**2).sum(-1).mean()) + 1)],
        rtol = 1e-5
    )


def test_a_response_spreading_at_a_constant_speed_reads_that_speed():
    """
    Asserts that shells of drones turning at times proportional to their
    distance from the first drone read the speed of that spread, and a reach
    of one where the farthest shell ends the flight turned through the whole
    turn.
    """
    plan      = short(turn_deg=90.0, turning_window_s=0.1)
    distances = array([0.0, 10.0, 10.0, 30.0, 30.0, 50.0, 50.0, 70.0, 70.0, 90.0, 90.0])

    speed, reach = response(
        distances = distances,
        plan      = plan,
        rotation  = exp(
            1j * pi / 2 * (arange(
                60
            )[:, None] >= (distances / 20.0 / plan.frame_s)[None])
        )
    )

    assert_allclose((speed, reach), (20.0, 1.0), rtol=1e-6)


def test_a_rod_s_speed_correlation_length_reads_its_share_of_the_extent():
    """
    Asserts that a rod 1 km long whose speed rises evenly along it reads its
    speed correlation length, where the correlation of the deviations from
    the mean speed first crosses zero, as that length's share of the rod's
    extent.
    """
    rod    = gridded(10.0 * arange(101), [0.0, 1.0], [0.0, 1.0])
    flying = stack([10.0 + rod[:, 0] / 100, zeros(len(rod)), zeros(len(rod))], -1)

    assert_allclose(
        laid(rod, flying).speed_correlation.speed_correlation_ratio,
        1000.0 / (1 + 3**0.5) / linalg.norm([1000.0, 1.0, 1.0]),
        rtol = 0.03
    )


@mark.parametrize(
    ("delay_s", "lag_s"),
    [param(0.0, 0.2, id="lag"), param(0.2, 0.0, id="delay"), param(0.1, 0.1, id="both")]
)
def test_a_replay_reads_each_neighbor_the_radio_s_delay_and_the_lag_back(
    delay_s : float,
    lag_s   : float
):
    """
    Asserts that replaying a flock whose drones all gain one meter per
    second across the course each frame, through the delayed heading under
    a radio delay and a lag summing to two frames, turns each drone toward
    the velocity two frames back, the first frames reading the first, while
    the overdamped heading with no delay, every neighbor flying as the drone
    does, turns none.
    """
    velocities = stack([full(20, 10.0), arange(20.0), zeros(20)], -1)
    flight     = laid(
        positions  = stack([zeros(12), 10.0 * arange(12), zeros(12)], -1),
        velocities = velocities[:, None]
    )
    delayed = replace(
        STILL,
        coupling = Constant(),
        heading  = Delayed(lag_s=lag_s) if lag_s else Overdamped(),
        radio    = Radio(delay_s=delay_s, loss=0.0, range_m=1e4)
    )
    behind = velocities[clip(arange(19) - 2, 0, None)] - velocities[:-1]

    assert_allclose(
        flight.drifts(AIR, replace(STILL, coupling=Constant())),
        0.0,
        atol = 1e-5
    )
    assert_allclose(
        flight.drifts(AIR, delayed),
        broadcast_to(
            asarray(
                across(7 * Constant().coupling_per_s * behind, velocities[:-1])
            )[None, :, None],
            (2, 19, 12, 3)
        ),
        atol = 1e-4
    )


@mark.parametrize(
    ("gap_m", "groups"),
    [param(44.0, 2.0, id="inside-the-hop"), param(46.0, 12.0, id="past-the-hop")]
)
def test_two_strings_of_drones_read_their_spacing_and_their_groups(
    gap_m  : float,
    groups : float
):
    """
    Asserts that two strings of six drones 200 m apart, each drone `gap_m`
    from the next, read that nearest-neighbor distance, and two groups where
    the gap sits inside the hop of three launch spacings, or one group per
    drone where it sits past it.
    """
    string = stack([gap_m * arange(6), zeros(6), zeros(6)], -1)
    flight = laid(concat([string, string + [0.0, 200.0, 0.0]]), [10.0, 0.0, 0.0])

    assert_allclose(flight.spacing_m, gap_m, rtol=1e-6)
    assert_allclose(flight.fragments, groups)


def test_a_settled_group_keeps_the_largest_group_and_its_mean_velocity():
    """
    Asserts that a string of eight drones 10 m apart flying east, beside a
    pair 500 m off flying north, reads as its largest group at every frame
    the plan picks, the eight drones and the east velocity, once the group
    holds more drones than the plan's seven neighbors.
    """
    string = stack([10.0 * arange(8), zeros(8), zeros(8)], -1)
    flight = laid(
        positions  = concat([string, [[500.0, 0.0, 0.0], [510.0, 0.0, 0.0]]]),
        velocities = concat([[[10.0, 0.0, 0.0]] * 8, [[0.0, 10.0, 0.0]] * 2])
    )

    for found in flight.settled_groups():
        assert len(found) == len(flight.plan.shape_frames)
        for cloud, motion in found:
            assert_allclose(cloud, string)
            assert_allclose(motion, [10.0, 0.0, 0.0])


def test_a_single_face_excludes_a_neighbor_at_the_border():
    """
    Asserts that the closest face alone excludes a tie at the border.
    """
    surface = asarray([[[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 3.0, 0.0]]])

    assert_array_equal(
        nearer(asarray([[0.5, 1.0]]), asarray([[1.0, 1.0, 1.0]]), surface),
        [[True, False]]
    )


def test_a_spin_the_friction_stops_within_the_step_leaves_the_heading():
    """
    Asserts that each command turns at the spin the step reaches, so a
    spin of 1 rad/s the friction stops within one step leaves every drone
    commanding east, where turning at the spin the step starts from would
    swing it 0.2 m/s north.
    """
    commands = pushed(
        flock = replace(flock_of(SPOTS, EAST), spins=array([[0.0, 0.0, 1.0]] * 9))
    )

    assert_allclose(commands, EAST, atol=1e-4)


def test_a_split_counts_once_and_an_alarm_reads_the_radius_over_its_own_frames(
    front: Air
):
    """
    Asserts that one drone breaking away adds one split. The alarm radius
    averages the frames of a firing that passes over the flock before the
    split and of one alarm after it, and a seed with neither records no
    front speed or alarm radius.
    """
    positions               = zeros((2, short().frames, 3, 3))
    positions[..., 0]       = [0.0, 3.0, 6.0]
    positions[:, 12:, 2, 0] = 60.0
    alarms = zeros(positions.shape)
    alarms[0, arange(3), arange(3), 0] = 2
    alarms[0, 12, 0, 0]                = 1
    flight = laid(positions, [10.0, 0.0, 0.0])
    flight = replace(flight, frames=replace(flight.frames, alarms=alarms))

    table = flight.escape_statistics(front, flight.alarmed)

    assert_array_equal(table.splits, [1, 1])
    assert_array_equal(table.firing_pulses, [1, 0])
    assert_allclose(
        table.alarm_radius_m,
        [(3 * sqrt(6) + sqrt(762)) / 4, float("nan")]
    )
    assert_allclose(table.front_speed_m_s, [30.0, float("nan")])
    assert_allclose(table.front_r2, [1.0, float("nan")])
    assert_allclose(table.excess_k, [10 * 1.05 + 2 / 3] * 2, rtol=1e-6)
    assert_allclose(table.end_radius_m, [sqrt(762)] * 2)
    assert_allclose(table.end_polarization, [1.0, 1.0])


def test_a_traveling_wave_reads_its_frequency_at_the_spectral_peak():
    """
    Asserts that a line of drones whose velocities across the course carry
    a wave at the flock's longest resolved wavelength, traveling at four
    thirds of a hertz, reads its spectral peak at that frequency, since the
    longest resolved wavelength leaves out a wave twice as fine and twice as
    strong traveling at 2 Hz.
    """
    spots  = stack([10.0 * arange(12), zeros(12), zeros(12)], -1)
    along  = spots[:, 0] - spots[:, 0].mean()
    times  = 0.1 * arange(20)[:, None]
    longer = cos(2 * pi * (along / (4 * along.std()) - 4 / 3 * times))
    swing  = longer + 2 * cos(2 * pi * (along / (2 * along.std()) - 2 * times))
    flight = laid(
        positions  = spots,
        velocities = stack([full(swing.shape, 10.0), swing, zeros(swing.shape)], -1)
    )

    assert_allclose(flight.spectral_peak_hz, 4 / 3, rtol=1e-5)


def test_a_triangulation_failure_in_three_dimensions_is_raised(
    monkeypatch: MonkeyPatch
):
    """
    Asserts that a failed triangulation of a solid cloud is reported.
    """
    def failed(_: ndarray):
        """
        Raises the error a failed triangulation reports.
        """
        raise QhullError("triangulation failed")

    monkeypatch.setattr(flights, "Delaunay", failed)
    with raises(QhullError, match="triangulation failed"):
        alpha_simplices(gridded(*[[0.0, 1.0]] * 3), 1.0)


def test_a_uniform_draw_fills_the_cloud_s_shape_with_as_many_points():
    """
    Asserts that a draw inside the α-shape of a tetrahedron's corners and
    center holds as many points as the cloud and every facet's half-space
    holds each, and that a reach narrower than every tetrahedron returns the
    cloud itself.
    """
    corners = array(
        [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]
    )
    cloud             = concat([corners, [[1.0, 1.0, 1.0]]])
    cells, _, volumes = alpha_simplices(cloud, 10.0)
    drawn             = uniform_in_shape(cells, cloud, default_rng(0), volumes)
    facets            = ConvexHull(corners).equations

    assert drawn.shape == (5, 3)
    assert (drawn @ facets[:, :3].T + facets[:, 3] <= 1e-9).all()
    cells, _, volumes = alpha_simplices(cloud, 0.1)
    assert_array_equal(uniform_in_shape(cells, cloud, default_rng(0), volumes), cloud)


def test_a_uniform_draw_leaves_the_gap_between_two_groups_empty():
    """
    Asserts that a uniform draw inside two disjoint cubes honors the
    original boundary even in the gap across their convex hull.
    """
    cube              = gridded(*[[0., 1., 2.]] * 3)
    cloud             = concat([cube, cube + [20., 0., 0.]])
    cells, _, volumes = alpha_simplices(cloud, 1.5)
    drawn             = uniform_in_shape(cells, cloud, default_rng(0), volumes)

    assert ((drawn[:, 0] <= 2.) | (drawn[:, 0] >= 20.)).all()
    assert (drawn[:, 0] < 2.).any() and (drawn[:, 0] > 20.).any()


def test_an_all_neighbor_flock_has_no_rearrangement_time():
    """
    Asserts that a flock whose drones each retain every other one reads no
    rearrangement time, there being no excess over chance to decay.
    """
    flight = laid(zeros((8, 3)), [1., 0., 0.], drones=8)
    assert flight.plan.neighbors == 7
    assert isnan(flight.rearrangement_s).all()


def test_an_alpha_shape_leaves_out_the_gap_a_convex_hull_spans():
    """
    Asserts that two lattices of 64 cubic meters 10 m apart, each drone
    shaken by up to a centimeter so no five sit on one sphere, read, under
    an α-shape whose reach spans a lattice step but not the gap, the volume
    of the two lattices alone and a border holding every drone on either
    lattice's faces, the faces across the gap among them, every other drone
    inside.
    """
    lattice = gridded(*[linspace(0.0, 4.0, 5)] * 3)
    shaken  = lattice + default_rng(0).uniform(-0.01, 0.01, lattice.shape)
    border, inside, volume = alpha_shape(
        concat([shaken, shaken + [14.0, 0.0, 0.0]]),
        1.5
    )
    faced = ((lattice == 0.0) | (lattice == 4.0)).any(-1)

    assert_allclose(volume, 128.0, rtol=0.01)
    assert_array_equal(border, concat([faced, faced]))
    assert_array_equal(inside, ~border)


def test_an_end_polarization_reads_the_last_thirty_seconds_alone(front: Air):
    """
    Asserts that two drones flying opposite ways until ten seconds into a
    forty-second flight, and together after it, read a polarization of one.
    """
    plan               = {"duration_s": 40.0, "frame_every": 25}
    velocities         = zeros((2, short(**plan).frames, 2, 3))
    velocities[..., 0] = 10.0
    velocities[:, :20, 1, 0] = -10.0
    flight = laid([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]], velocities, **plan)

    table = flight.escape_statistics(front, flight.alarmed)

    assert_allclose(table.end_polarization, [1.0, 1.0])


def test_an_off_frame_turn_keeps_the_ranked_flank_across_chunks(
    composite   : Composite,
    monkeypatch : MonkeyPatch
):
    """
    Asserts that an off-frame turn commands the initiators each seed
    records, that both measurements read that mask and the last frame before
    onset, and that a second batch of seeds reuses the compiled scan.
    """
    plan = short(
        drones      = 13,
        turn_at_s   = 1.06,
        turn_deg    = 90.0,
        turn_ramp_s = 0.0
    )
    monkeypatch.setattr(flights, "CHUNK_S", 0.5)
    traces = []

    def launched(*args: object) -> State:
        """
        Counts traces at launch.
        """
        traces.append("launch")
        return opened(*args)

    def scanned(**kwargs: object) -> tuple[State, Flock]:
        """
        Counts traces of the scan across all equal-sized chunks.
        """
        traces.append("scan")
        return kept(**kwargs)

    monkeypatch.setattr(flights, "opened", launched)
    monkeypatch.setattr(flights, "kept", scanned)
    flight = Flight.flown(AIR, composite, plan)
    assert traces == ["launch", "scan"]
    repeat = Flight.flown(AIR, composite, plan.changed(seed=plan.seed + 1))
    assert traces == ["launch", "scan"]
    assert not allclose(flight.frames.positions, repeat.frames.positions)
    assert_array_equal(flight.turn.step, [53, 53])
    changed = linalg.norm(
        flight.frames.commands[:, 10] - flight.unturned.commands[:, 10],
        axis = -1
    ) > 1
    assert_array_equal(flight.turn.initiators, changed)
    for seed, (mask, cloud, rotation, velocities) in enumerate(flight.turns()):
        assert_array_equal(mask, changed[seed])
        assert_array_equal(cloud, flight.turn.positions[seed])
        assert not allclose(cloud, flight.frames.positions[seed, 9])
        assert len(rotation) == 11
        assert_array_equal(velocities, flight.frames.velocities[seed, 10:])
    monkeypatch.setattr(flights, "flank_initiators", None)
    assert isfinite(flight.turn_response).all()
    assert flight.equal_radius_cv.shape == (plan.seeds,)


def test_both_groups_share_one_border_search(monkeypatch: MonkeyPatch):
    """
    Asserts that reading both the flock and the uniform null builds one
    border index and gives exactly the readings each mode sees alone.
    """
    cloud          = gridded(*[linspace(0.0, 4.0, 5)] * 3)
    nearest_border = flights.nearer
    calls          = []

    def recorded(distances: ndarray, points: ndarray, surface: ndarray) -> ndarray:
        """
        Records how many points each query checks.
        """
        calls.append(len(points))
        return nearest_border(distances, points, surface)

    monkeypatch.setattr(flights, "nearer", recorded)
    vectors, masks, _ = ranked_frame(
        cloud,
        7,
        default_rng(20),
        (False, True),
        ones(3),
        1.5
    )
    assert len(calls) == 1
    for index, uniform in enumerate((False, True)):
        frame, mask, _ = ranked_frame(
            cloud,
            7,
            default_rng(20),
            (uniform,),
            ones(3),
            1.5
        )
        assert_array_equal(vectors[index], frame[0])
        assert_array_equal(masks[index], mask[0])

    assert calls[0] == sum(calls[1:])


def test_drones_holding_their_places_keep_every_neighbor_through_the_flight():
    """
    Asserts that drones holding their places keep each neighbor of the first
    settled frame at every later frame, so no lag closes the estimator's
    window and the rearrangement time reads one plus twice the settled
    frames past the first.
    """
    flight = laid(
        positions  = stack([10.0 * arange(12), zeros(12), zeros(12)], -1),
        velocities = [10.0, 0.0, 0.0]
    )
    plan = flight.plan

    assert_allclose(
        flight.rearrangement_s,
        (2 * (plan.frames - plan.framed(plan.settled_s)) - 1) * plan.frame_s
    )


@mark.parametrize("bins", [linspace(0.0, 60.0, 33), arange(61)])
def test_each_frame_counts_unordered_pairs_on_both_edges(
    bins        : ndarray,
    monkeypatch : MonkeyPatch
):
    """
    Asserts that the shells count each unordered pair once, including
    coincident drones, fractional distances, bin edges, and a drone beyond
    the last edge.
    """
    monkeypatch.setattr(flights, "CLOUD_BLOCK", 7)
    cloud = gridded(concat([bins, [0.0, 0.75, 61.0]]), [0.0], [0.0])
    assert_array_equal(pair_counts(bins, cloud), histogram(pdist(cloud), bins)[0])


def test_each_frame_without_bin_ties_needs_only_the_tree(monkeypatch: MonkeyPatch):
    """
    Asserts that a frame without boundary ties is counted from the tree
    alone, building no distance matrices.
    """
    cloud = default_rng(4).normal(size=(300, 3))
    bins  = linspace(0.0, 5.0, 33)
    monkeypatch.setattr(flights, "pdist", None)
    monkeypatch.setattr(flights, "cdist", None)
    assert_array_equal(pair_counts(bins, cloud), histogram(pdist(cloud), bins)[0])


@mark.parametrize("dtype", ["float32", "float64"])
@mark.parametrize(
    ("extent", "point"),
    [
        param(20.0, (20.0, 2**-22, 0.0), id="last-edge"),
        param(60.0, (1.8749999999999998, 2.1073424255447017e-08, 0.0), id="interior")
    ]
)
def test_pairs_follow_the_rounded_distance_at_a_bin_edge(
    dtype  : str,
    extent : float,
    point  : tuple[float, float, float]
):
    """
    Asserts that a pair lands in the shell its rounded distance falls in,
    on the last edge and just below an interior one, where comparing squares
    gives another bin.
    """
    bins  = linspace(0.0, extent, 33)
    cloud = asarray([(0.0, 0.0, 0.0), point], dtype=dtype)
    assert_array_equal(pair_counts(bins, cloud), histogram(pdist(cloud), bins)[0])


def test_each_seed_of_the_batch_flies_as_it_does_alone(
    composite : Composite,
    flight    : Flight
):
    """
    Asserts that the frames `vmap` gives each seed match the frames one
    flight of that seed's key gives with no batch.
    """
    plan = short()

    seed     = split(key(plan.seed), plan.seeds)[1]
    _, alone = jit(kept, static_argnames=("count", "plan"))(
        air       = AIR,
        composite = composite,
        count     = plan.frames,
        first     = 0,
        key       = seed,
        plan      = plan,
        state     = opened(composite, seed, plan)
    )

    assert_allclose(flight.frames.positions[1], alone.positions, atol=1e-3)
    assert_allclose(flight.frames.velocities[1], alone.velocities, atol=1e-4)


@mark.parametrize("seed", range(3))
def test_each_seed_reads_the_same_metrics_alone_as_in_a_batch(
    composite   : Composite,
    monkeypatch : MonkeyPatch,
    seed        : int
):
    """
    Asserts that a turning flight gives each seed the initiators and the
    flock statistics a flight of that seed's key gives with no seed beside
    it, leaving out the uniform null. The null draws by the seed's row, and
    its `uniform_anisotropy` can differ even on one draw, at a rank pooling
    directions along one line, where the two smallest eigenvalues coincide
    and rounding settles the eigenvector read.
    """
    turning = {
        "drones"      : 13,
        "turn_at_s"   : 1.06,
        "turn_deg"    : 90.0,
        "turn_ramp_s" : 0.0
    }
    batched = Flight.flown(AIR, composite, short(seeds=3, **turning))
    keys    = split(key(batched.plan.seed), batched.plan.seeds)
    monkeypatch.setattr(
        flights,
        "split",
        lambda held, count=2:
            keys[seed : seed + 1] if count == 1 else split(held, count)
    )
    alone = Flight.flown(AIR, composite, short(seeds=1, **turning))
    drawn = ["uniform_anisotropy", "uniform_cosine_sq"]

    assert_array_equal(alone.turn.initiators[0], batched.turn.initiators[seed])
    assert_datasets_close(
        alone.statistics.drop_vars(drawn),
        batched.statistics.isel(seed=[seed]).drop_vars(drawn),
        atol = 1e-3
    )


@mark.parametrize(
    ("fixed", "held"),
    [param(True, True, id="fixed"), param(False, False, id="free")]
)
def test_a_fixed_speed_keeps_every_drone_at_the_cruise(
    composite : Composite,
    fixed     : bool,
    held      : bool
):
    """
    Asserts that every drone whose climb or descent stays inside the plant's
    bounds commands `cruise_m_s` at every kept frame under a speed slot
    holding the speed fixed, and that the commanded speeds spread under one
    leaving it free, inside the range the confinement holds.
    """
    plan     = short()
    commands = Flight.flown(
        AIR,
        replace(composite, speed=Marginal(fixed=fixed)),
        plan
    ).frames.commands
    speeds = linalg.norm(commands, axis=-1)
    inside = (-composite.plant.descent_m_s < commands[..., 2]) & (
        commands[..., 2] < composite.plant.climb_m_s
    )

    assert allclose(speeds[inside], plan.cruise_m_s, rtol=1e-4) == held
    assert plan.airspeeds_m_s[0] < speeds.min() <= speeds.max() < plan.airspeeds_m_s[1]


@mark.parametrize(
    ("added", "reach"),
    [param(0.0, 0.0, id="rotating"), param(pi / 2, 1.0, id="turned")]
)
def test_a_flock_rotating_as_a_whole_reads_only_the_rotation_its_turn_adds(
    added : float,
    reach : float
):
    """
    Asserts that drones all rotating together read, against an unturned
    flight rotating with them, only the rotation added from the turn on, no
    reach where none is added and the whole turn for a further quarter turn,
    and no speed where every shell joins at once.
    """
    spots            = stack([10.0 * arange(12), zeros(12), zeros(12)], -1)
    whole            = 0.05 * arange(1, 21)[:, None] * ones(12)
    unturned, turned = (
        laid(
            positions  = spots,
            velocities = 10.0 * stack(
                [cos(angles), sin(angles), zeros(angles.shape)],
                -1
            ),
            turn_deg = 90.0
        )
        for angles in (whole, whole + where(arange(20) >= 10, added, 0.0)[:, None])
    )

    turn = Turn(
        initiators = broadcast_to(arange(12) == 0, (2, 12)),
        positions  = turned.frames.positions[:, 9],
        reference  = turned.frames.headings[:, 9, 0],
        step       = full(2, 10 * turned.plan.frame_every)
    )
    assert_allclose(
        replace(turned, turn=turn, unturned=unturned.frames).turn_response,
        [[0.0, 0.0], [reach, reach]],
        atol = 1e-6
    )


def test_each_step_of_a_flight_reads_a_draw_of_its_own(composite: Composite):
    """
    Asserts that a noise slot holding each step's draw as its force holds
    another force at every step, each kept as a frame, so no two steps read
    one draw.
    """
    forces = asarray(
        Flight.flown(
            AIR,
            replace(composite, noise=Drawn()),
            short(frame_every=1)
        ).frames.forces
    )

    assert (diff(sort(forces[..., 0], axis=1), axis=1) != 0).all()


def test_equal_radius_turns_read_low_cv_while_parallel_path_turns_read_high_cv():
    """
    Asserts that `turning_radius_cv` reads near zero where every follower
    turns at one common radius and well above 0.30 where outer followers
    turn on wider radii than inner ones.
    """
    plan = short(
        duration_s  = 4.0,
        frame_every = 2,
        turn_at_s   = 1.0,
        turn_deg    = 60.0
    )
    initiators    = zeros(12, dtype=bool)
    initiators[0] = True
    times         = plan.frame_s * arange(25)[:, None]
    equal_rot     = exp(1j * clip(ones((1, 12)) * times, 0.0, plan.turn_rad))
    equal_vel     = broadcast_to(array([10.0, 0.0, 0.0]), (24, 12, 3))

    spread_speeds = linspace(5.0, 20.0, 12)[None, :, None]
    spread_rates  = linspace(1.5, 0.4, 12)[None, :]
    spread_rot    = exp(1j * clip(spread_rates * times, 0.0, plan.turn_rad))
    spread_vel    = broadcast_to(array([1.0, 0.0, 0.0]), (24, 12, 3)) * spread_speeds

    assert turning_radius_cv(initiators, plan, equal_rot, equal_vel) < 0.01
    assert turning_radius_cv(initiators, plan, spread_rot, spread_vel) > 0.30


def test_flat_and_collapsed_flocks_keep_their_extent():
    """
    Asserts that a rod and a point, where no hull encloses any volume and no
    speed varies, keep their extents and read no speed correlation.
    """
    for length in (0.0, 1.0):
        cloud               = gridded(arange(8) * length, [0.0], [0.0])
        curve, extent, zero = correlated(cloud, linspace(0.0, 1.0, 33), ones(8))
        assert extent == 7 * length
        assert isnan(zero) and isnan(curve).all()


@mark.parametrize(
    "angles",
    [
        param([0.0, 1.0], id="too-few-frames"),
        param([0.0, 0.0, 0.0], id="no-turn"),
        param([1.0, 1.0, 1.0], id="no-angular-speed")
    ]
)
def test_a_turn_without_three_measurable_radii_reads_nan(angles: list[float]):
    """
    Asserts that a short record, too little rotation, or a turn below the
    rate floor leaves the variation in turning radii unreadable.
    """
    assert isnan(
        turning_radius_cv(
            initiators = zeros(3, dtype=bool),
            plan       = short(turn_deg=60.0),
            rotation   = exp(1j * asarray(angles)[:, None]) * ones(3),
            velocities = ones((len(angles) - 1, 3, 3))
        )
    )


def test_giant_fraction_and_sky_visibility_follow_flock_geometry():
    """
    Asserts that `giant_fraction` reads the share of drones in the largest
    connected component under `reach_m`, and `mean_sky_visibility` is
    scale-invariant, approaches one for widely separated drones, and falls
    as the flock tightens.
    """
    cluster = stack([10.0 * arange(9), zeros(9), zeros(9)], -1)
    stray   = stack([10.0 * arange(3), full(3, 200.0), zeros(3)], -1)
    flight  = laid(concat([cluster, stray]), [10.0, 0.0, 0.0])

    assert_allclose(flight.giant_fraction, 0.75)

    lattice = gridded(*[linspace(0.0, 4.0, 4)] * 3)
    tight   = mean_sky_visibility(lattice, opacity_scale=3.0, radius_m=0.32)
    sparse  = mean_sky_visibility(lattice * 5.0, opacity_scale=3.0, radius_m=0.32)
    scaled  = mean_sky_visibility(lattice * 10.0, opacity_scale=3.0, radius_m=3.2)

    assert 0.0 < tight < sparse < 1.0
    assert_allclose(scaled, tight, rtol=1e-5)
    assert mean_sky_visibility(zeros((0, 3))) == 1.0
    assert isfinite(mean_sky_visibility(array([[0.0, 0.0, 0.0], [1e5, 0.0, 0.0]])))


def test_headings_fluctuating_afresh_each_frame_relax_within_one_frame():
    """
    Asserts that 48 drones whose headings fluctuate about the course afresh
    at each frame, with no memory of the last, read an autocorrelation time
    of one frame.
    """
    plan   = short(drones=48, duration_s=40.0)
    flight = laid(
        positions  = stack([10.0 * arange(48), zeros(48), zeros(48)], -1),
        velocities = [10.0, 0.0, 0.0] + default_rng(0).normal(
            size = (plan.frames, 48, 3)
        ),
        drones     = 48,
        duration_s = 40.0
    )

    assert_allclose(flight.autocorrelation_s, plan.frame_s, rtol=0.1)


def test_lines_of_three_drones_read_their_first_g_r_peak_over_shell_volume():
    """
    Asserts that four lines of three drones 10 m apart, each line far from
    the others, read the first peak of $g(r)$ at the bin holding 10 m, its
    height the eight pairs there over that bin's shell beside the four pairs
    at 20 m over theirs.
    """
    line   = stack([10.0 * arange(3), zeros(3), zeros(3)], -1)
    flight = laid(
        positions  = concat([line + [0.0, 200.0 * row, 0.0] for row in range(4)]),
        velocities = [10.0, 0.0, 0.0]
    )
    centers = flight.centers
    near    = 8 / centers[5] ** 2

    assert_allclose(
        flight.peak,
        ([centers[5]] * 2, [32 * near / (near + 4 / centers[10] ** 2)] * 2),
        rtol = 1e-5
    )


def test_long_flights_report_each_completed_batch_and_remainder(
    capsys      : CaptureFixture[str],
    monkeypatch : MonkeyPatch
):
    """
    Asserts that progress follows each complete batch of ranks and the last
    partial one, leaving the first two frames quiet on their own.
    """
    cloud  = gridded(*[[0., 1., 2.]] * 3)
    flight = laid(cloud, [10.,0.,0.], drones=len(cloud))
    group  = (cloud, ones(3))
    monkeypatch.setattr(flights, "RANK_BATCH", 2)

    frames = flight.ranked_frames([group] * 3, (False,), 0)
    next(frames)
    next(frames)
    assert capsys.readouterr().out == ""
    list(frames)
    assert capsys.readouterr().out.splitlines() == [
        "seed 1/2, 2/3 frames ranked", "seed 1/2, 3/3 frames ranked"
    ]

    list(flight.ranked_frames([group] * 2, (False,), 0))
    assert capsys.readouterr().out == ""


def test_one_step_moves_each_drone_along_its_old_velocity_inside_the_plant(
    composite: Composite
):
    """
    Asserts that one step under no Brownian increment moves each drone by
    `step_s` times the velocity it held, stops a descent at the ground, and
    leaves each command inside the plant's bounds.
    """
    plan   = short()
    launch = plan.launched(key(plan.seed))
    launch = replace(
        launch,
        positions  = launch.positions.at[0, 2].set(plan.step_s / 2),
        velocities = launch.velocities.at[0, 2].set(-1.0)
    )
    still = zeros(launch.velocities.shape)

    moved = stepped(
        air       = AIR,
        composite = composite,
        flock     = launch,
        inbox     = Inbox.from_broadcast(launch, composite.radio, launch),
        key       = key(plan.seed),
        path      = lambda *_: (still, still),
        plan      = plan,
        t         = array(0.0)
    )

    expected = launch.positions + plan.step_s * launch.velocities
    assert_allclose(moved.positions, expected.at[0, 2].set(0.0), rtol=1e-5)
    assert_allclose(composite.plant.held(moved.commands), moved.commands)


def test_orbital_roost_turns_a_radial_flock_without_bisecting():
    """
    Asserts that a compact flock launched near the western roost rim on an
    exact radial outward course banks coherently counterclockwise without
    bisecting, keeping `giant_fraction` at least 0.95 and every drone inside
    the roost disk.
    """
    settings  = Settings()
    composite = replace(
        Composite.from_settings(settings),
        cohesion = Projection().scaled(settings.plan.similarity),
        radio    = replace(settings.radio, range_m=150.0)
    )
    plan = settings.plan.changed(
        center_m    = (350.0, 1000.0, 150.0),
        course_deg  = 180.0,
        drones      = 40,
        duration_s  = 45.0,
        scatter_deg = 2.0,
        seeds       = 2,
        settled_s   = 5.0,
        spacing_m   = 12.0
    )
    flown = Flight.flown(AIR, composite, plan)
    spots = asarray(flown.frames.positions)
    roost = settings.roost

    headings = asarray(flown.frames.headings)
    assert float(flown.giant_fraction.mean()) >= 0.95
    assert float(flown.polarization.mean()) >= 0.90
    assert (
        linalg.norm(spots[..., :2] - asarray(roost.center_m), axis=-1) <= roost.radius_m
    ).all()
    assert float(headings[..., 1].mean(axis=2).min()) < -0.5
    assert float(headings[:, -1, :, 0].mean()) > 0.0


@mark.parametrize(
    ("curve", "expected"),
    [
        param([1.0, 0.5, -0.1, 0.3], 2, id="crossing"),
        param([1.0, 0.0], 1, id="zero"),
        param([1.0, 0.5], 2, id="none")
    ]
)
def test_the_first_zero_is_the_first_value_at_or_below_zero(
    curve    : list[float],
    expected : int
):
    """
    Asserts that `first_zero` finds the first value at or below zero, or the
    curve's length where none is.
    """
    assert first_zero(array(curve)) == expected


def test_rearrangement_uses_each_seed_s_first_frame_across_batches(
    monkeypatch: MonkeyPatch
):
    """
    Asserts that a changing pair of flocks gives exactly the time of one
    query over every seed and frame, with each query limited to two frames
    from a single seed.
    """
    plan      = short()
    points    = default_rng(1).normal(size=(plan.seeds, plan.frames, plan.drones, 3))
    flight    = laid(points, [10.0, 0.0, 0.0])
    settled   = asarray(flight.settled.positions)
    nearest   = flights.nearest
    neighbors = nearest(plan.neighbors, settled)
    floor     = plan.neighbors / (plan.drones - 1)
    curves    = (
        neighbors[..., None] == neighbors[:, :1, :, None, :]
    ).any(-2).mean((-2, -1))
    expected = [integrated(
        (curve - floor) / (1 - floor),
        plan.frame_s
    ) for curve in curves]
    calls = []

    def queried(count: int, positions: ndarray) -> ndarray:
        """
        Records how many frames each query's trees cover.
        """
        calls.append(positions.shape)
        return nearest(count, positions)

    monkeypatch.setattr(flights, "RANK_BATCH", 2)
    monkeypatch.setattr(flights, "nearest", queried)

    assert_array_equal(flight.rearrangement_s, expected)
    assert sum(shape[0] for shape in calls) == plan.seeds * settled.shape[1]
    assert all(len(shape) == 3 and shape[0] <= 2 for shape in calls)


def test_response_uses_the_last_populated_shell():
    """
    Asserts that a turn with two followers reads the farthest one's peak
    rotation from the last populated shell, and no speed, which two shells
    cannot fit.
    """
    assert_allclose(response(arange(3), short(turn_deg=90), full((6, 3), 1j)), (0, 1))


def test_speeds_alternating_along_a_rod_cross_zero_in_the_first_bin():
    """
    Asserts that drones along a rod whose speeds alternate between neighbors
    read a speed correlation already negative in its first bin, so its zero
    falls at that bin's center.
    """
    rod = stack(
        [arange(64.0), *default_rng(0).uniform(-0.01, 0.01, (2, 64))],
        -1
    )
    curve, extent, zero = correlated(rod, linspace(0.0, 1.0, 33), rod[:, 0] % 2)

    assert curve[0] < 0
    assert_allclose(zero, extent / 64)


def test_speeds_rising_along_a_rod_cross_zero_at_its_finite_size_point():
    """
    Asserts that drones along a rod 1,000 m long, their speed rising
    linearly along it, read a speed correlation positive near and negative
    far, crossing zero at the length over one plus the square root of three,
    where the mean over pairs a given distance apart of the product of two
    fluctuations about the mean vanishes on a line, and an extent of the
    rod's length.
    """
    rod                 = gridded(10.0 * arange(101), [0.0, 1.0], [0.0, 1.0])
    curve, extent, zero = correlated(rod, linspace(0.0, 1.0, 33), rod[:, 0])

    assert curve[0] > 0 > curve[-1]
    assert_allclose(extent, linalg.norm([1000.0, 1.0, 1.0]))
    assert_allclose(zero, 1000.0 / (1 + 3**0.5), rtol=0.03)


@mark.parametrize(
    ("turn_deg", "expected_side"),
    [
        param(60.0, -1, id="left-turn-picks-right-flank"),
        param(-60.0, 1, id="right-turn-picks-left-flank")
    ]
)
def test_flank_initiators_pick_the_outer_flank_banking_inward(
    expected_side : int,
    turn_deg      : float
):
    """
    Asserts that a counterclockwise turn picks the rightmost drones along
    the mean heading and a clockwise turn picks the leftmost, each banking
    inward across the flock.
    """
    plan      = short(drones=25, turn_deg=turn_deg, turn_fraction=0.08)
    positions = stack([zeros(25), arange(-12.0, 13.0), zeros(25)], -1)
    headings  = broadcast_to(array([1.0, 0.0, 0.0]), (25, 3))
    mask      = flank_initiators(headings, plan, positions)

    assert int(mask.sum()) == plan.turn_initiators == 2
    assert (positions[mask, 1] * expected_side > 0).all()


@mark.slow(35_000)
def test_quartic_soliton_propagates_an_inward_flank_turn_at_starling_scale():
    """
    Asserts that at starling scale under an inward-banking 60° flank
    turn, the calibrated `Quartic` soliton inertial spin propagates a
    linear turn wave inside the empirical 20 to 40 m/s starling band with
    far-shell reach at least 0.70, equal-radius CV below 0.30, and an
    overdamped spontaneous spectral peak at or below 0.35 Hz, outperforming
    `Overdamped`.
    """
    plan = Plan(
        drones           = 200,
        duration_s       = 4.5,
        frame_every      = 2,
        seeds            = 3,
        settled_s        = 1.0,
        spacing_m        = 0.58,
        starling_m       = 0.916,
        step_s           = 0.005,
        turn_at_s        = 1.5,
        turn_deg         = 60.0,
        turn_fraction    = 0.08,
        turn_ramp_s      = 0.35,
        turning_window_s = 0.05
    )
    base = Composite(
        cohesion = Centered(),
        contact  = HardSphere(),
        coupling = Constant(),
        escape   = Escape(),
        heading  = Quartic(),
        noise    = White(amplitude=1.6),
        plant    = Plant(
            climb_m_s       = 10.0,
            climbing_m_s2   = 100.0,
            descending_m_s2 = 100.0,
            descent_m_s     = 10.0,
            lag_s           = 0.005,
            level_m_s       = 20.0,
            level_m_s2      = 100.0
        ),
        radio = Radio(
            delay_s = 0.0,
            loss    = 0.0,
            range_m = 100.0,
            rate_hz = 200.0,
            slots   = 16
        ),
        roost   = Centroid(stiffness_per_s2=0.0),
        speed   = Marginal(amplitude=0.0, fixed=True),
        thermal = Thermal()
    )
    quartic_flight    = Flight.flown(AIR, base, plan)
    overdamped_flight = Flight.flown(AIR, replace(base, heading=Overdamped()), plan)
    spontaneous       = Flight(
        composite = base,
        frames    = quartic_flight.unturned,
        plan      = plan.changed(turn_deg=0.0)
    )

    q_speed, q_reach = quartic_flight.turn_response
    overdamped       = overdamped_flight.turn_response

    assert 20.0 <= float(quartic_flight.wave_speed_m_s.mean()) <= 40.0
    assert float(q_speed.mean()) > 15.0
    assert float(q_reach.mean()) >= 0.70
    assert float(quartic_flight.equal_radius_cv.mean()) < 0.30
    assert float(spontaneous.spectral_peak_hz.mean()) <= 0.35
    assert float(q_reach.mean()) > float(overdamped[1].mean())
    assert float(q_speed.mean()) > float(overdamped[0].mean())


def test_stragglers_past_the_shape_s_reach_leave_the_border_density_alone():
    """
    Asserts that a jittered lattice reads the same border density, each
    drone's from its nearest-neighbor distance, with five drones 8.7 m apart
    along its diagonal from (20, 20, 20), which no tetrahedron narrower than
    the reach holds, as without them.
    """
    lattice = gridded(*[linspace(0.0, 4.0, 5)] * 3) + default_rng(0).uniform(
        -0.01,
        0.01,
        (125, 3)
    )
    strays = concat([lattice, 20.0 + 5.0 * arange(5.0)[:, None] * ones(3)])

    assert_allclose(
        *(
            ratio_on_border(cloud, 1.5, KDTree(cloud).query(cloud, 2)[0][:, 1])
            for cloud in (strays, lattice)
        )
    )


def test_stragglers_past_the_shape_s_reach_leave_the_crossing_speed_alone():
    """
    Asserts that a lattice of 729 drones 10 m apart, each turning once a
    turn spreading at 20 m/s from its center reaches it, reads the same
    crossing speed beside 300 drones 104 m apart along the diagonal from
    (500, 500, 500), which no tetrahedron narrower than the reach holds and
    which turn while the lattice turns, as alone.
    """
    steps   = 10.0 * arange(-4, 5)
    lattice = gridded(steps, steps, steps)

    def spread(cloud: ndarray) -> float:
        """
        Reads the crossing speed of `cloud`, its drones past the lattice
        turning at 6.5 s.
        """
        starts                = 5.0 + linalg.norm(cloud, axis=1) / 20.0
        starts[len(lattice):] = 6.5
        angle = pi / 2 / (1 + exp(-(0.1 * arange(200)[:, None] - starts) / 0.2))
        return crossed(
            clouds     = broadcast_to(cloud, (200, *cloud.shape)),
            frame_s    = 0.1,
            reach_m    = 15.0,
            velocities = 10.0 * stack([cos(angle), sin(angle), zeros(angle.shape)], -1),
            window     = 20
        )

    assert_allclose(
        spread(concat([lattice, 500.0 + 60.0 * arange(300.0)[:, None] * ones(3)])),
        spread(lattice),
        rtol = 0.02
    )


def test_the_frames_table_holds_each_kept_frame_at_its_time(flight: Flight):
    """
    Asserts that the frames table lays out the positions and velocities by
    seed, time, drone, and axis, each frame at the end of its steps.
    """
    table = flight.dataset

    assert table.positions.dims == ("seed", "time", "drone", "axis")
    assert table.positions.shape == (2, 20, 12, 3)
    assert_allclose(table.time, 0.1 * arange(1, 21))


def test_the_initiating_flank_banks_inward_and_reaches_the_flock(composite: Composite):
    """
    Asserts that from `turn_at_s` on, the initiating flank banks inward
    through `turn_deg`, that the unturned flight in the same batch matches
    every frame before the turn and never turns, and that the turn's speed
    and reach read as finite values.
    """
    plan = short(
        duration_s  = 4.0,
        turn_at_s   = 1.0,
        turn_deg    = 90.0,
        turn_ramp_s = 0.0
    )
    flown = Flight.flown(AIR, composite, plan)

    speed, reach = flown.turn_response
    start        = plan.framed(plan.turn_at_s)
    for seed in range(plan.seeds):
        initiators = flank_initiators(
            asarray(flown.frames.headings)[seed, start - 1],
            plan,
            asarray(flown.frames.positions)[seed, start - 1]
        )
        assert (
            linalg.norm(
                asarray(flown.frames.commands)[seed, start:, initiators]
                - asarray(flown.unturned.commands)[seed, start:, initiators],
                axis = -1
            ) > 1
        ).all()

    assert_array_equal(flown.unturned.positions[:, :10], flown.frames.positions[:, :10])
    assert isfinite(speed).all()
    assert (speed >= 0).all()
    assert isfinite(reach).all()


def test_the_largest_group_reads_its_own_shape_apart_from_a_stray_pair():
    """
    Asserts that drones in pairs on each axis at 30, 20, and 10 m from the
    center read axes of 1 to 2 to 3 as the largest group, beside a pair of
    drones 500 m off that the hop of three launch spacings leaves apart.
    """
    spots = concat(
        [
            diag([30.0, 20.0, 10.0]),
            -diag([30.0, 20.0, 10.0]),
            [[500.0, 0.0, 0.0], [510.0, 0.0, 0.0]]
        ]
    )

    assert_allclose(
        laid(spots, [10.0, 0.0, 0.0]).group_aspect_ratios,
        [[1.0, 2.0, 3.0]] * 2,
        rtol = 1e-5
    )


def test_the_largest_group_s_shape_averages_the_frames_a_shape_interval_apart():
    """
    Asserts that a flock holding axes of 1 to 2 to 3 through the first
    second and 1 to 1 to 3 through the next reads their mean, 1 to 1.5 to 3,
    from its settled frames one second apart.
    """
    first  = concat([diag([30.0, 20.0, 10.0]), -diag([30.0, 20.0, 10.0])])
    second = concat([diag([30.0, 10.0, 10.0]), -diag([30.0, 10.0, 10.0])])
    spots  = where((arange(20) < 10)[:, None, None], first, second)

    assert_allclose(
        laid(spots, [10.0, 0.0, 0.0]).group_aspect_ratios,
        [[1.0, 1.5, 3.0]] * 2,
        rtol = 1e-5
    )


def test_the_radio_s_range_reaches_the_replay_and_the_flight():
    """
    Asserts that two strings of drones 100 m apart replay otherwise under a
    range shorter than the gap than under one spanning it, and that a short
    flight flies otherwise under a range shorter than its spacing.
    """
    string = stack([10.0 * arange(6), zeros(6), zeros(6)], -1)
    flight = laid(concat([string, string + [0.0, 100.0, 0.0]]), [10.0, 0.0, 0.0])
    reach  = {
        range_m: replace(
            STILL,
            cohesion = Centroid(),
            radio    = Radio(delay_s=0.0, loss=0.0, range_m=range_m)
        )
        for range_m in (50.0, 1e4)
    }

    assert not allclose(flight.drifts(AIR, reach[50.0]), flight.drifts(AIR, reach[1e4]))
    assert not allclose(
        Flight.flown(
            AIR,
            Composite.from_settings(Settings(radio=Radio(range_m=5.0))),
            short()
        ).frames.positions,
        Flight.flown(
            AIR,
            Composite.from_settings(Settings(radio=Radio(range_m=1e4))),
            short()
        ).frames.positions
    )


def test_the_radio_s_table_reaches_the_replay():
    """
    Asserts that a string of drones a meter apart across their heading
    replays otherwise under a table of eight senders than under one of
    twenty-four, since the cohesion's centrality reads every sender the
    table holds.
    """
    flight = laid(stack([zeros(30), arange(30.0), zeros(30)], -1), [10.0, 0.0, 0.0])
    table  = {
        slots: replace(
            STILL,
            cohesion = Centered(),
            radio    = Radio(delay_s=0.0, loss=0.0, slots=slots)
        )
        for slots in (8, 24)
    }

    assert not allclose(flight.drifts(AIR, table[8]), flight.drifts(AIR, table[24]))


def test_the_statistics_table_holds_each_statistic_by_seed(flight: Flight):
    """
    Asserts that the statistics table holds one value per seed of each
    statistic, the alignments by distance bin and by rank, the neighbors'
    anisotropy and cosine by rank beside their uniform null, the
    polarization between zero and one, and no turn's response where the plan
    sets none.
    """
    table = flight.statistics

    assert set(table.data_vars) == {
        "alignment_by_distance", "alignment_by_rank", "aspect_ratio",
        "autocorrelation_s", "border_density", "equal_radius_cv",
        "fragments", "giant_fraction", "neighbor_anisotropy",
        "neighbor_cosine_sq", "peak_height", "peak_m",
        "polarization", "sky_visibility", "spacing_m",
        "spectral_peak_hz", "turn_rate_per_s", "turn_reach",
        "turn_speed_m_s", "uniform_anisotropy", "uniform_cosine_sq"
    }
    for name, read in zip(
        ("neighbor_anisotropy", "neighbor_cosine_sq"),
        flight.anisotropy(),
        strict = True
    ):
        assert_allclose(table[name], read)
    for name, read in zip(
        ("uniform_anisotropy", "uniform_cosine_sq"),
        flight.anisotropy(uniform=True),
        strict = True
    ):
        assert_allclose(table[name], read)
    assert dict(table.sizes) == {"distance": 32, "rank": 7, "seed": 2}
    assert_allclose(table.distance[[0, -1]], (1 / 16, 4 - 1 / 16))
    assert ((table.polarization > 0) & (table.polarization <= 1)).all()
    assert isnan(table.equal_radius_cv).all()
    assert isnan(table.turn_reach).all()
    assert isnan(table.turn_speed_m_s).all()
    assert flight.unturned is None
    assert (table.fragments >= 1).all()
    assert ((table.giant_fraction > 0) & (table.giant_fraction <= 1)).all()
    assert ((table.sky_visibility > 0) & (table.sky_visibility <= 1)).all()


@mark.slow
@mark.parametrize("drones", [100, 200, 400])
def test_projection_holds_marginal_opacity_and_border_density_across_sizes(drones: int):
    """
    Asserts that flights of 100, 200, and 400 drones under `Projection`
    cohesion with omnidirectional visual sensing and the chiral orbital
    roost hold `giant_fraction` at least 0.95, `border_density` above 1.1,
    `sky_visibility` in 0.20 to 0.42, and `group_aspect_ratios[2]` in 4.02
    to 6.94.
    """
    settings  = Settings()
    composite = replace(
        Composite.from_settings(settings),
        cohesion = Projection().scaled(settings.plan.similarity),
        radio    = replace(settings.radio, range_m=150.0)
    )
    plan  = settings.plan.changed(drones=drones, duration_s=120.0, seeds=4)
    flown = Flight.flown(AIR, composite, plan)

    assert float(flown.giant_fraction.mean()) >= 0.95
    assert float(flown.border_density.mean()) > 1.1
    assert 0.20 <= float(flown.sky_visibility.mean()) <= 0.42
    assert 4.02 <= float(flown.group_aspect_ratios.mean(0)[2]) <= 6.94


def test_the_still_statistics_hold_each_statistic_by_seed(flight: Flight):
    """
    Asserts that the still-air statistics hold one value per seed of each
    statistic set beside a norm, the speed correlation by the share of the
    extent at each bin's center, the largest radio group within the flock,
    and the neighbors' anisotropy and cosine by rank on the flock and on its
    uniform null.
    """
    table = flight.still_statistics

    assert set(table.data_vars) == {
        "aspect_ratio", "autocorrelation_s", "border_density", "connected",
        "extent_m", "group_speed_m_s", "middle_aspect_ratio", "neighbor_anisotropy",
        "neighbor_cosine_sq", "polarization", "rearrangement_s",
        "spacing_m", "speed_correlation", "speed_correlation_ratio",
        "uniform_anisotropy", "uniform_cosine_sq", "wave_speed_m_s"
    }
    assert dict(table.sizes) == {"rank": 7, "seed": 2, "share": 32}
    assert_allclose(table.share[[0, -1]], (1 / 64, 1 - 1 / 64))
    assert ((table.connected > 0) & (table.connected <= 1)).all()


def test_two_clusters_past_the_radio_s_range_read_half_the_flock_connected():
    """
    Asserts that two strings of six drones 10 m apart, the strings 200 m
    apart, past the radio's range of 50 m, read the largest group the radio
    joins as half the flock.
    """
    string = stack([10.0 * arange(6), zeros(6), zeros(6)], -1)

    assert_allclose(
        laid(concat([string, string + [0.0, 200.0, 0.0]]), [10.0, 0.0, 0.0]).connected,
        0.5
    )


def test_uniform_draws_repeat_with_a_negative_seed():
    """
    Asserts that a negative seed repeats its own null, distinct from the
    same positive seed, whose draw keeps the original sequence, and from a
    two-word positive seed that would absorb a trailing sign.
    """
    cloud  = gridded(*[[0.0, 1.0, 2.0]] * 3)
    flight = laid(
        positions  = cloud,
        seed       = -1,
        drones     = len(cloud),
        velocities = [10.0, 0.0, 0.0]
    )
    positive = laid(
        positions  = cloud,
        seed       = 1,
        drones     = len(cloud),
        velocities = [10.0, 0.0, 0.0]
    )
    groups   = [(cloud, ones(3))]
    negative = next(flight.ranked_frames(groups, (True,), 0))[0]
    original = ranked_frame(
        cloud,
        flight.plan.neighbors,
        default_rng([1, 0]),
        (True,),
        ones(3),
        flight.reach_m
    )[0]

    assert_array_equal(next(flight.ranked_frames(groups, (True,), 0))[0], negative)
    assert_array_equal(next(positive.ranked_frames(groups, (True,), 0))[0], original)
    assert (negative != original).any()

    wide = laid(
        positions  = cloud,
        seed       = 2**32 + 1,
        drones     = len(cloud),
        velocities = [10.0, 0.0, 0.0]
    )
    second = next(flight.ranked_frames(groups, (True,), 1))[0]
    assert (second != next(wide.ranked_frames(groups, (True,), 1))[0]).any()
    assert (second != negative).any()


def test_visibility_sums_each_silhouette_across_partial_blocks(
    monkeypatch: MonkeyPatch
):
    """
    Asserts that visibility summed in blocks matches the whole cloud's
    where the last block of observers and silhouettes is partial, with a
    coincident pair included.
    """
    cloud    = default_rng(2).normal(size=(13, 3))
    cloud[0] = cloud[-1]
    expected = mean_sky_visibility(cloud)
    assert 0 < expected < 1
    monkeypatch.setattr(flights, "CLOUD_BLOCK", 4)
    assert_allclose(mean_sky_visibility(cloud), expected, rtol=1e-12)


def threatened(composite: Composite, drones: int, duration_s: float) -> Flight:
    """
    Flies the default plan at `drones` for `duration_s` under `composite`
    through the parametric threat's air.
    """
    settings = Settings()
    return Flight.flown(
        WrfOutput.from_settings(settings).air,
        composite,
        settings.plan.changed(drones=drones, duration_s=duration_s)
    )
