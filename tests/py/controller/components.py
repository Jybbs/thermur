"""
Pins each component against its source's form, and the property every one
of them keeps, meaning that moving a drone another drone cannot sense leaves
the second drone's action as it stands.
"""

from common.drones import flock_of, still_air, viewed
from equinox       import filter_jit, tree_at
from jax           import Array, lax, tree, vmap
from jax.numpy     import argsort, array, concatenate, exp, flatnonzero, isfinite, linalg, linspace, newaxis, sqrt
from jax.numpy     import zeros
from jax.random    import key, normal, split, uniform
from numpy.testing import assert_allclose
from pytest        import mark, param, raises

from thermur.controller.components import (
    Anisotropic,
    Centered,
    Centroid,
    Consensus,
    Conserved,
    Constant,
    Cruise,
    Delayed,
    Elastic,
    Fitted,
    HardSphere,
    Home,
    InertialSpin,
    Intrinsic,
    Marginal,
    Metric,
    Nonmutual,
    Overdamped,
    Persistent,
    Projection,
    Quartic,
    Rising,
    Salient,
    Vectorial,
    Weighted,
    White,
    Zig
)
from thermur.controller.schemas import (
    Component,
    Composite,
    Inbox,
    Noise,
    Observation,
    across,
    fibonacci_sphere,
    nearest,
    unit
)
from thermur.environment.air   import Air
from thermur.environment.plant import Plant
from thermur.metrics.schemas   import Plan
from thermur.metrics.trials    import Trial
from thermur.pipeline.settings import Settings

COMPOSITES = {
    name: composite
    for trial in Trial.listed()
    for name, composite in trial.composites(
        Composite.from_settings(Settings()),
        Plan().similarity
    ).items()
}

AIR = still_air()

NEIGHBORS = Plan().neighbors

DRONES = 2 * NEIGHBORS + 2


@filter_jit
def acted(
    air        : Air,
    composite  : Composite,
    positions  : Array,
    velocities : Array
) -> Array:
    """
    Computes the last drone's command rate and the rate of change of its
    spin, followed by the amplitude of its command's noise, each drone
    sensing as many nearest neighbors in `air` within the radio's range as a
    flight does, having heard each one's state at once.
    """
    flock  = flock_of(positions, velocities)
    sensed = Observation.sensed(
        air,
        NEIGHBORS,
        Plan().cruise_m_s,
        flock,
        Inbox.from_broadcast(flock, composite.radio, flock),
        0.0
    )
    accelerations, spun = vmap(composite)(sensed)
    return concatenate(
        [
            accelerations[-1],
            spun[-1],
            vmap(composite.noise.amplitudes)(sensed)[0][-1, newaxis]
        ]
    )


@mark.parametrize("composite", COMPOSITES.values(), ids=COMPOSITES.keys())
@mark.parametrize(
    ("seed", "pick", "distance", "direction"),
    [
        param(0, 0, 1.0, (1.0, 0.0, 0.0), id="nearest-1-m-past-along-x"),
        param(0, -1, 501.0, (-1.0, 0.0, 0.0), id="farthest-501-m-past-against-x"),
        param(1, 0, 1.0, (0.0, 0.0, 1.0), id="nearest-1-m-past-straight-up"),
        param(
            2**16,
            -1,
            501.0,
            (0.0, 0.0, -1.0),
            id = "farthest-501-m-past-straight-down"
        ),
        param(42, 0, 251.0, (-1.0, -1.0, -1.0), id="nearest-251-m-past-on-a-diagonal"),
        param(2**15, -1, 1.0, (0.1, 0.01, 0.0), id="farthest-1-m-past-short-vector")
    ]
)
def test_moving_a_drone_the_last_drone_cannot_hear_leaves_an_action_as_it_stands(
    composite : Composite,
    direction : tuple[float, float, float],
    distance  : float,
    pick      : int,
    seed      : int
):
    """
    Pins locality under the default composite and every candidate.

    Moves the nearest or the farthest of the drones outside the last drone's
    radio range along `direction`, to `distance` past the farther of that
    range and the last drone's farthest neighbor, and asserts that the last
    drone's acceleration and the amplitude of its noise hold.
    """
    position_key, velocity_key = split(key(seed))
    positions  = 40 * normal(position_key, (DRONES, 3))
    velocities = 10 * normal(velocity_key, (DRONES, 3))
    apart      = linalg.norm(positions - positions[-1], axis=-1)
    reach      = max(
        float(apart[nearest(NEIGHBORS, positions)[-1]].max()),
        composite.radio.range_m
    )
    unheard = flatnonzero(apart[:-1] > composite.radio.range_m)
    moved   = positions.at[unheard[argsort(apart[unheard])][pick]].set(
        positions[-1] + (reach + distance) * unit(array(direction))
    )

    assert_allclose(
        acted(
            air        = AIR,
            composite  = composite,
            positions  = moved,
            velocities = velocities
        ),
        acted(
            air        = AIR,
            composite  = composite,
            positions  = positions,
            velocities = velocities
        ),
        atol = 1e-5
    )


@mark.parametrize(
    ("component", "observation", "expected"),
    [
        param(
            Anisotropic(across=1.0, coupling_per_s=0.3),
            viewed([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0]]),
            [0.3, 0.6],
            id = "anisotropic"
        ),
        param(
            Constant(coupling_per_s=0.6),
            viewed([[10.0, 0.0, 0.0], [0.0, 30.0, 0.0]]),
            [0.6, 0.6],
            id = "constant"
        ),
        param(
            Metric(coupling_per_s=0.6, onset_k=5.0, range_m=25.0),
            viewed([[10.0, 0.0, 0.0], [30.0, 0.0, 0.0]], excess=10.0),
            [0.6, 0.0],
            id = "metric-hot"
        ),
        param(
            Salient(alpha=1.0, coupling_per_s=0.5, lag_s=1.0),
            viewed(
                [[10.0, 0.0, 0.0], [-10.0, 0.0, 0.0]],
                delayed   = array([[10.0, 4.0, 0.0], [10.0, 4.0, 0.0]]),
                neighbors = array([[10.0, 4.0, 0.0], [10.0, 4.0, 0.0]])
            ),
            [1.0, 0.0],
            id = "salient-on-the-neighbor-ahead-alone"
        ),
        param(
            Salient(alpha=1.0, coupling_per_s=0.5, lag_s=1.0),
            viewed([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0]]),
            [0.5, 0.5],
            id = "salient-with-no-line-of-sight-turning"
        ),
        param(
            Salient(alpha=1.0, coupling_per_s=0.5, lag_s=1.0),
            viewed(
                [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0]],
                delayed   = array([[10.0, 0.0, 0.0], [10.0, 0.0, 0.0]]),
                neighbors = array([[10.0, 4.0, 0.0], [10.0, 0.0, 0.0]])
            ),
            [1.0, 0.0],
            id = "salient-on-the-one-neighbor-whose-motion-changed"
        ),
        param(
            Metric(coupling_per_s=0.6, onset_k=5.0, range_m=25.0),
            viewed([[10.0, 0.0, 0.0], [30.0, 0.0, 0.0]]),
            [0.6, 0.6],
            id = "metric-cool"
        ),
        param(
            Metric(coupling_per_s=0.6, onset_k=5.0, range_m=25.0),
            viewed([[10.0, 0.0, 0.0], [30.0, 0.0, 0.0]], excess=5.0),
            [0.6, 0.0],
            id = "metric-at-onset"
        ),
        param(
            Metric(coupling_per_s=0.6, onset_k=5.0, range_m=25.0),
            viewed([[10.0, 0.0, 0.0], [25.0, 0.0, 0.0]], excess=10.0),
            [0.6, 0.6],
            id = "metric-at-range"
        ),
        param(
            Weighted(coupling_per_s=1.2, range_m=20.0),
            viewed([[20.0, 0.0, 0.0]]),
            [1.2 * exp(-1.0)],
            id = "weighted"
        )
    ]
)
def test_each_coupling_weights_its_neighbors_by_its_source_s_form(
    component   : Component,
    expected    : list[float],
    observation : Observation
):
    """
    Asserts that each coupling sets the rate at which a drone aligns with
    each neighbor as the system it comes from does, by rank, bearing,
    distance, or the heat of the air.
    """
    assert_allclose(component(observation), expected, rtol=1e-6)


@mark.parametrize(
    ("component", "observation", "expected"),
    [
        param(
            Centroid(stiffness_per_s2=0.1),
            viewed([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0]]),
            [0.5, 0.5, 0.0],
            id = "centroid"
        ),
        param(
            Consensus(centering=0.5),
            viewed([[10.0, 0.0, 0.0]], neighbors=array([[10.0, 1.0, 0.0]])),
            [0.0, 1.5, 0.0],
            id = "consensus"
        ),
        param(
            Cruise(cruise_m_s=10.0, relaxation_s=2.0),
            viewed([[10.0, 0.0, 0.0]], velocity=(0.0, 6.0, 0.0)),
            [0.0, 2.0, 0.0],
            id = "cruise"
        ),
        param(
            Delayed(),
            viewed([[10.0, 0.0, 0.0]], delayed=array([[10.0, -1.0, 0.0]])),
            [0.0, -1.0, 0.0],
            id = "delayed"
        ),
        param(
            Home(band_m=20.0, height_m=100.0, stiffness_per_s2=0.5),
            viewed([[10.0, 0.0, 0.0]], position=array([1000.0, 1000.0, 130.0])),
            [0.0, 0.0, -10.0],
            id = "home-heading-for-the-rim"
        ),
        param(
            Elastic(rest_m=18.0, stiffness_per_s2=0.024),
            viewed([[20.0, 0.0, 0.0]]),
            [0.048, 0.0, 0.0],
            id = "elastic"
        ),
        param(
            Fitted(
                bearing          = 0.5,
                range_m          = 40.0,
                rest_m           = 18.0,
                stiffness_per_s2 = 0.024
            ),
            viewed([[40.0, 0.0, 0.0]]),
            [0.024 * 22.0 / 2.0 * 1.5, 0.0, 0.0],
            id = "fitted"
        ),
        param(
            HardSphere(sphere_m=1.0, spread_m=2.0, weight_m_s2=8.0),
            viewed([[3.0, 0.0, 0.0], [0.0, 0.5, 0.0]]),
            [-4.0 * exp(-0.5), -4.0, 0.0],
            id = "hard-sphere"
        ),
        param(
            HardSphere(sphere_m=1.0, spread_m=2.0, weight_m_s2=8.0),
            viewed([[3.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.0]]),
            [-4.0 * exp(-0.5), -4.0, 0.0],
            id = "hard-sphere-past-an-unfilled-rank"
        ),
        param(
            Nonmutual(asymmetry=0.5),
            viewed(
                [[10.0, 0.0, 0.0], [-10.0, 0.0, 0.0]],
                neighbors = array([[10.0, 1.0, 0.0], [10.0, 3.0, 0.0]])
            ),
            [0.0, 1.5 * 1.0 + 0.5 * 3.0, 0.0],
            id = "nonmutual"
        ),
        param(
            Overdamped(),
            viewed([[10.0, 0.0, 0.0]], neighbors=array([[10.0, 1.0, 0.0]])),
            [0.0, 1.0, 0.0],
            id = "overdamped"
        ),
        param(
            Quartic(quartic=10.0),
            viewed([[10.0, 0.0, 0.0]], neighbors=array([[10.0, 2.0, 0.0]])),
            [0.0, 2.0 * (1 + 10.0 * 4.0 / 100.0), 0.0],
            id = "quartic"
        ),
        param(
            Centered(blind_deg=90.0, sphere_m=0.2, weight_m_s2=12.0),
            viewed([[10.0, 0.0, 0.0], [-10.0, 0.0, 0.0], [0.0, 10.0, 0.0]]),
            [2.0, 2.0, 0.0],
            id = "centered-at-the-border"
        ),
        param(
            Centered(blind_deg=90.0, sphere_m=0.2, weight_m_s2=12.0),
            viewed(
                [
                    [10.0, 0.0, 0.0],
                    [-10.0, 0.0, 0.0],
                    [0.0, 10.0, 0.0],
                    [0.0, 0.0, 0.0]
                ]
            ),
            [2.0, 2.0, 0.0],
            id = "centered-past-an-unfilled-rank"
        ),
        param(
            Centered(blind_deg=90.0, sphere_m=0.2, weight_m_s2=12.0),
            viewed(
                [
                    [10.0, 0.0, 0.0],
                    [-10.0, 0.0, 0.0],
                    [0.0, 10.0, 0.0],
                    [0.0, -10.0, 0.0]
                ]
            ),
            [0.0, 0.0, 0.0],
            id = "centered-inside"
        ),
        param(
            Centered(blind_deg=90.0, sphere_m=5.0, weight_m_s2=12.0),
            viewed([[10.0, 0.0, 0.0], [0.0, 2.0, 0.0]]),
            [12.0 * 2**0.5 / 4, 0.0, 0.0],
            id = "centered-past-the-hard-sphere"
        ),
        param(
            Centered(blind_deg=90.0, sphere_m=0.2, weight_m_s2=12.0),
            viewed(
                [[10.0, 0.0, 0.0], [-10.0, 0.0, 0.0], [0.0, 10.0, 0.0]],
                centrality = array(0.5)
            ),
            [3.0, 3.0, 0.0],
            id = "centered-on-every-held-sender"
        )
    ]
)
def test_each_force_follows_its_source_s_form(
    component   : Component,
    expected    : list[float],
    observation : Observation
):
    """
    Asserts that each heading, cohesion, and contact accelerates a drone as
    the system it comes from does, from the neighbors' offsets, velocities,
    and delayed velocities.
    """
    assert_allclose(component(observation), expected, atol=1e-6, rtol=1e-5)


@mark.parametrize(
    ("heat", "observation", "expected"),
    [
        param(
            Rising(bound_m_s2=5.0),
            viewed([[10.0, 0.0, 0.0]], excess=4.0, rising=-0.5),
            [0.0, 0.0, 0.0],
            id = "falling"
        ),
        param(
            Rising(bound_m_s2=5.0),
            viewed([[10.0, 0.0, 0.0]], excess=6.0, rising=0.0),
            [0.0, 0.0, 0.0],
            id = "holding-past-the-onset"
        ),
        param(
            Rising(bound_m_s2=5.0),
            viewed(
                [[10.0, 0.0, 0.0]],
                excess    = 1.0,
                rising    = 0.5,
                neighbors = array([[10.0, 2.0, 0.0]])
            ),
            [0.0, 0.94 * 10.0 / 8.0, 0.0],
            id = "rising-8-s-short-of-the-onset-neighbors-left"
        ),
        param(
            Rising(bound_m_s2=5.0),
            viewed(
                [[10.0, 0.0, 0.0]],
                excess    = 1.0,
                rising    = 0.5,
                neighbors = array([[10.0, -2.0, 0.0]])
            ),
            [0.0, -0.94 * 10.0 / 8.0, 0.0],
            id = "rising-8-s-short-of-the-onset-neighbors-right"
        ),
        param(
            Rising(bound_m_s2=5.0),
            viewed([[10.0, 0.0, 0.0]], excess=1.0, rising=0.5),
            [0.0, 0.94 * 10.0 / 8.0, 0.0],
            id = "rising-neighbors-along-the-course-turns-left"
        ),
        param(
            Rising(bound_m_s2=5.0),
            viewed(
                [[10.0, 0.0, 0.0]],
                excess    = 1.0,
                rising    = 0.5,
                neighbors = array([[10.0, -0.001, 0.0]])
            ),
            [0.0, -0.94 * 10.0 / 8.0, 0.0],
            id = "rising-neighbor-just-right-of-the-course-turns-right"
        ),
        param(
            Rising(bound_m_s2=5.0),
            viewed(
                [[10.0, 0.0, 0.0], [20.0, 0.0, 0.0]],
                excess    = 5.0,
                rising    = 0.5,
                neighbors = array([[10.0, 0.0, 0.0], [10.0, -1e-6, 0.0]])
            ),
            [0.0, -5.0, 0.0],
            id = "rising-parallel-neighbor-preserves-a-small-rightward-heading"
        ),
        param(
            Rising(bound_m_s2=5.0),
            viewed(
                [[10.0, 0.0, 0.0], [20.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                excess    = 5.0,
                rising    = 0.5,
                neighbors = array([[12.0, 5.0, 0.0], [3.0, -4.0, 0.0], [0.0, 1.0, 0.0]])
            ),
            [0.0, -5.0, 0.0],
            id = "rising-averages-only-heard-headings-regardless-of-speed"
        ),
        param(
            Rising(bound_m_s2=5.0),
            viewed(
                [[7.0, 4.0, 0.0]],
                excess   = 1.0,
                rising   = 0.5,
                velocity = (7.0, 4.0, 0.0)
            ),
            [-0.94 * 4.0 / 8.0, 0.94 * 7.0 / 8.0, 0.0],
            id = "rising-parallel-on-a-diagonal-turns-left"
        ),
        param(
            Rising(bound_m_s2=5.0),
            viewed(
                [[7.0, 4.0, 0.0]],
                excess    = 1.0,
                rising    = 0.5,
                neighbors = array([[7.004, 3.993, 0.0]]),
                velocity  = (7.0, 4.0, 0.0)
            ),
            [0.94 * 4.0 / 8.0, -0.94 * 7.0 / 8.0, 0.0],
            id = "rising-neighbor-just-right-of-a-diagonal-turns-right"
        ),
        param(
            Rising(bound_m_s2=5.0),
            viewed([[0.0, 0.0, 0.0]], excess=1.0, rising=0.5),
            [0.0, 0.94 * 10.0 / 8.0, 0.0],
            id = "rising-hearing-no-neighbor-turns-left"
        ),
        param(
            Rising(bound_m_s2=5.0),
            viewed(
                [[10.0, 0.0, 0.0]],
                excess   = 1.0,
                rising   = 0.5,
                velocity = (10.0, 0.0, 0.0),
                air      = {"excess": array(1.0)}
                | dict(zip("uvw", array([-10.0, 10.0, 0.0]), strict=True)),
                neighbors = array([[10.0, 0.0, 0.0]])
            ),
            [0.94 * 10.0 / 8.0, 0.0, 0.0],
            id = "rising-across-the-ground-course-in-wind"
        ),
        param(
            Rising(bound_m_s2=5.0),
            viewed(
                [[10.0, 0.0, 0.0]],
                excess   = 1.0,
                rising   = 0.5,
                velocity = (6.0, 0.0, 8.0)
            ),
            [0.0, 0.94 * 6.0 / 8.0, 0.0],
            id = "rising-in-a-climb-reads-the-horizontal-speed"
        ),
        param(
            Rising(bound_m_s2=5.0),
            viewed([[10.0, 0.0, 0.0]], excess=4.9, rising=1.0),
            [0.0, 5.0, 0.0],
            id = "rising-fast-capped-at-the-bound"
        ),
        param(
            Rising(bound_m_s2=5.0),
            viewed([[10.0, 0.0, 0.0]], excess=4.99, rising=1e-3),
            [0.0, 0.94 * 10.0 * 1e-3 / 0.01, 0.0],
            id = "rising-just-short-of-the-onset"
        ),
        param(
            Rising(bound_m_s2=5.0),
            viewed([[10.0, 0.0, 0.0]], excess=5.0, rising=1e-3),
            [0.0, 5.0, 0.0],
            id = "rising-at-the-onset"
        ),
        param(
            Rising(bound_m_s2=5.0),
            viewed([[10.0, 0.0, 0.0]], excess=8.0, rising=1e-3),
            [0.0, 5.0, 0.0],
            id = "rising-past-the-onset"
        ),
        param(
            Settings().heat,
            viewed([[10.0, 0.0, 0.0]], excess=8.0, rising=1.0),
            [0.0, 0.0, 0.0],
            id = "the-settings-default-off"
        )
    ]
)
def test_a_rising_reading_turns_a_drone_across_its_ground_course(
    expected    : list[float],
    heat        : Rising,
    observation : Observation
):
    """
    Asserts that the heat turn adds nothing while the drone's reading of
    the excess falls or holds, and while it rises turns the drone across its
    ground course toward its heard neighbors' side, the left on a tie, by
    `turn` times its ground speed over its time to reach the onset, at most
    the bound, and at the bound from the onset on.
    """
    assert_allclose(heat(observation), expected, atol=1e-6, rtol=1e-4)


@mark.parametrize(
    ("low", "high"),
    [
        param(1.0, 1.0, id="at-the-drone-s-own-speed"),
        param(0.5, 1.5, id="at-half-to-one-and-a-half-times-its-speed")
    ]
)
def test_a_rising_reading_never_turns_a_drone_right_of_parallel_neighbors(
    high : float,
    low  : float
):
    """
    Asserts that the heat turn points left on each of 200,000 random courses
    whose seven heard neighbors fly parallel to the drone, each at a speed
    from `low` to `high` times its own, where rounding alone separates their
    mean heading from the course.
    """
    course_key, speed_key = split(key(0))
    courses               = 8 * normal(course_key, (200_000, 3))
    speeds = uniform(speed_key, (len(courses), 7), maxval=high, minval=low)
    heat   = Rising(bound_m_s2=5.0)
    view   = viewed([[10.0, 0.0, 0.0]] * speeds.shape[1], excess=6.0, rising=0.5)

    turns = filter_jit(
        vmap(
            lambda course, speed: heat(
                tree_at(
                    lambda held: (held.ground, held.neighbors, held.velocity),
                    view,
                    (course, speed[:, newaxis] * course, course)
                )
            )
        )
    )(courses, speeds)

    leftward = courses[:, 0] * turns[:, 1] - courses[:, 1] * turns[:, 0]
    assert courses[leftward <= 0].tolist() == []


@mark.parametrize(
    ("noise", "observation", "expected"),
    [
        param(
            Intrinsic(copying_per_s=1.0, spontaneous=3.7),
            viewed([[10.0, 0.0, 0.0]]),
            (3.7, 0.0),
            id = "intrinsic-agreeing"
        ),
        param(
            Intrinsic(copying_per_s=1.0, spontaneous=3.7),
            viewed([[10.0, 0.0, 0.0]], neighbors=array([[10.0, 3.0, 0.0]])),
            (sqrt(3.7**2 + 3.0), 0.0),
            id = "intrinsic-disagreeing"
        ),
        param(
            Persistent(persistence_s=0.5, strength_m_s2=3.0),
            viewed([[10.0, 0.0, 0.0]]),
            (0.0, 6.0),
            id = "persistent"
        ),
        param(
            Vectorial(amplitude=4.1, floor=0.3),
            viewed([[10.0, 0.0, 0.0]]),
            (4.1, 0.0),
            id = "vectorial-ordered"
        ),
        param(
            Vectorial(amplitude=4.1, floor=0.3),
            viewed(
                [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0]],
                neighbors = array([[10.0, 0.0, 0.0], [-10.0, 0.0, 0.0]])
            ),
            (4.1 / 0.3, 0.0),
            id = "vectorial-disordered"
        ),
        param(White(amplitude=4.2), viewed([[10.0, 0.0, 0.0]]), (4.2, 0.0), id="white"),
        param(Zig(amplitude=4.2), viewed([[10.0, 0.0, 0.0]]), (4.2, 0.0), id="zig")
    ]
)
def test_each_noise_scales_its_increments_by_its_source_s_form(
    expected    : tuple[float, float],
    noise       : Noise,
    observation : Observation
):
    """
    Asserts that each noise scales the Brownian increment on a drone's
    velocity and on its force as the system it comes from does.
    """
    assert_allclose(noise.amplitudes(observation), expected, rtol=1e-6)


def test_a_conserved_spin_relaxes_toward_the_mean_of_its_neighbors_spins():
    """
    Asserts that a drone spinning at 0.4 beside neighbors spinning at 0.2
    and 0 relaxes at `friction / inertia_s` times its mean difference from
    them, 0.3, and relaxes no further once they spin as it does.
    """
    conserved = Conserved(friction=0.5, inertia_s=2.0)
    apart     = viewed(
        [[10.0, 0.0, 0.0], [20.0, 0.0, 0.0]],
        spin  = array([0.0, 0.0, 0.4]),
        spins = array([[0.0, 0.0, 0.2], [0.0, 0.0, 0.0]])
    )
    alike = viewed(
        [[10.0, 0.0, 0.0], [20.0, 0.0, 0.0]],
        spin  = array([0.0, 0.0, 0.4]),
        spins = array([[0.0, 0.0, 0.4], [0.0, 0.0, 0.4]])
    )

    assert_allclose(
        conserved.steered(zeros(3), apart)[1],
        [0.0, 0.0, -0.075],
        atol = 1e-6
    )
    assert_allclose(conserved.steered(zeros(3), alike)[1], 0.0, atol=1e-6)


def test_a_copied_zig_starts_at_once_where_the_radio_s_delay_outlasts_the_cue():
    """
    Asserts that a drone copying a zig the radio delivers later than its
    reaction time and the cue's starts the zig at once, its wait held at
    zero.
    """
    assert_allclose(
        ZIG.excited(
            delay_s     = 3.0,
            draw        = array(0.0),
            observation = viewed(
                [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0]],
                forces = array([[4.5, -1.0, 0.0], [0.0, 0.0, 0.0]])
            ),
            step_s = 0.1,
            turn   = array([0.0, 0.0, 0.0])
        ),
        (5.0, -1.0, 0.0),
        atol = 1e-6
    )


def test_a_marginal_speed_imitates_the_neighbors_and_restores_the_cruise():
    """
    Asserts that the speed slot pulls a drone along its velocity by the
    weighted differences in speed with its neighbors, and pushes a drone
    off the cruise speed back by the negative gradient of the potential, `8
    lambda (u^2 - v0^2)^3 u / v0^6`.
    """
    speed = Marginal(confinement_per_s=0.2)
    slow  = viewed([[10.0, 0.0, 0.0]] * 2, neighbors=array([[11.0, 0.0, 0.0]] * 2))
    fast  = viewed([[10.0, 0.0, 0.0]], velocity=(12.0, 0.0, 0.0), cruise=array(10.0))

    assert_allclose(speed(slow), [2.0, 0.0, 0.0], rtol=1e-6)
    assert_allclose(
        speed(fast),
        [-8 * 0.2 * (144.0 - 100.0) ** 3 * 12.0 / 10.0**6, 0.0, 0.0],
        rtol = 1e-5
    )


def test_a_marginal_speed_kicks_only_along_the_velocity():
    """
    Asserts that the speed slot scales the part of an increment along the
    drone's velocity by its amplitude and leaves out the part across it.
    """
    view = viewed([[10.0, 0.0, 0.0]], velocity=(0.0, 10.0, 0.0))

    assert_allclose(
        Marginal(amplitude=0.5).kicked(array([3.0, 4.0, 5.0]), view),
        [0.0, 2.0, 0.0]
    )


def test_a_marginal_speed_s_curvature_is_flat_at_the_cruise():
    """
    Asserts that the potential's curvature along the velocity is zero at
    the cruise speed, the marginal confinement, and matches the second
    derivative of `lambda (u^2 - v0^2)^4 / v0^6` away from it.
    """
    speed = Marginal(confinement_per_s=0.2)
    gap   = 15.2**2 - 100.0

    assert_allclose(speed.stiffness(10.0, 10.0), 0.0, atol=1e-6)
    assert_allclose(
        speed.stiffness(10.0, 15.2),
        8 * 0.2 / 10.0**6 * (6 * 15.2**2 * gap**2 + gap**3),
        rtol = 1e-4
    )


def test_a_marginal_speed_steps_stably_across_the_starling_airspeeds():
    """
    Asserts that one step of the default plan times the default potential's
    curvature stays at or below two at every speed from 6.9 to 15.2 m/s, so
    a step narrows the gap between two nearly equal speeds there.
    """
    plan = Plan()

    assert plan.step_s * abs(
        vmap(Marginal().stiffness, in_axes=(None, 0))(
            plan.cruise_m_s,
            linspace(*plan.airspeeds_m_s, 64)
        )
    ).max() <= 2


def test_a_persistent_force_enters_the_acceleration_and_decays():
    """
    Asserts that the persistent noise adds the force a drone holds to its
    acceleration and relaxes that force over its persistence time, where
    every other noise adds and relaxes nothing.
    """
    force = array([1.0, -2.0, 0.5])
    view  = viewed([[10.0, 0.0, 0.0]], force=force)

    assert_allclose(Persistent(persistence_s=2.0)(view), force)
    assert_allclose(Persistent(persistence_s=2.0).relaxation(view), -force / 2.0)
    assert_allclose(White()(view), 0.0)
    assert_allclose(White().relaxation(view), 0.0)


def test_a_salient_coupling_reads_each_neighbor_where_it_stood_a_window_earlier():
    """
    Asserts that neighbors abeam and at 45° ahead, each drifting 4 m/s
    across the drone's flight, turn through `atan(0.4)` and `pi / 4 -
    atan(0.6)` over a window of 1 s, and take rates in proportion.
    """
    rates = Salient(alpha=0.0, coupling_per_s=0.5, lag_s=1.0)(
        viewed(
            [[10.0, 0.0, 0.0], [10.0, 10.0, 0.0]],
            delayed   = array([[10.0, 4.0, 0.0], [10.0, 4.0, 0.0]]),
            neighbors = array([[10.0, 4.0, 0.0], [10.0, 4.0, 0.0]])
        )
    )

    assert_allclose(rates, [0.60834, 0.39166], rtol=1e-4)


def test_a_salient_coupling_shares_the_constant_coupling_s_sum_by_salience():
    """
    Asserts that two neighbors whose lines of sight turn through 0.1974 and
    0.0500 radians over the window, `atan(0.2)` and `atan(0.05)`, take rates
    in proportion to those angles, summing to the constant coupling's sum
    over the two.
    """
    rates = Salient(alpha=0.0, coupling_per_s=0.5, lag_s=1.0)(
        viewed(
            [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0]],
            delayed   = array([[10.0, 0.0, 0.0], [10.0, 0.0, 0.0]]),
            neighbors = array([[10.0, 4.0, 0.0], [11.0, 0.0, 0.0]])
        )
    )

    assert_allclose(rates.sum(), 1.0, rtol=1e-5)
    assert_allclose(rates[0], 0.79803, rtol=1e-4)


def test_a_zig_s_chance_of_spreading_grows_with_each_zigging_neighbor():
    """
    Asserts that a resting drone hearing two of its seven neighbors zig
    through one whole zig copies them where the draw of 0.2 falls below the
    chance of 1 - (6/7)**2, about 0.265, which one zigging neighbor's 1/7
    would leave it short of.
    """
    assert_allclose(
        ZIG.excited(
            delay_s     = 1.0,
            draw        = array(0.2),
            observation = viewed(
                [[10.0 * (index + 1), 0.0, 0.0] for index in range(7)],
                forces = array([[4.5, -1.0, 0.0]] * 2 + [[0.0, 0.0, 0.0]] * 5)
            ),
            step_s = ZIG.zig_s,
            turn   = array([0.0, 0.0, 0.0])
        ),
        (6.0, -1.0, 0.0),
        atol = 1e-6
    )


def test_an_inertial_spin_carries_its_spin_along_the_turn_a_force_makes():
    """
    Asserts that a force across the velocity turns the spin a drone holds at
    the rate `turning x spin`, `turning` being the force's torque `v x force
    / |v|^2`, beside the friction's relaxation.
    """
    turned, spun = InertialSpin(friction=0.5, inertia_s=2.0).steered(
        array([0.0, 0.0, 1.0]),
        viewed([[10.0, 0.0, 0.0]], spin=array([0.0, 0.0, 0.2]))
    )

    assert_allclose(turned, [0.0, 2.0, 1.0], atol=1e-6)
    assert_allclose(spun, [-0.02, 0.0, -0.05], atol=1e-6)


def test_an_inertial_spin_holds_at_the_spin_its_pull_sets():
    """
    Asserts that a drone spinning at the torque of its pull, `v x pull /
    |v|^2`, keeps that spin at a friction of one and turns its velocity as
    the overdamped heading does.
    """
    neighbors = array([[10.0, 3.0, 1.0]])
    pull      = Overdamped()(viewed([[10.0, 0.0, 0.0]], neighbors=neighbors))
    view      = viewed(
        [[10.0, 0.0, 0.0]],
        neighbors = neighbors,
        spin      = array([0.0, -pull[2], pull[1]]) / 10.0
    )

    turned, spun = InertialSpin(friction=1.0, inertia_s=4.0).steered(zeros(3), view)

    assert_allclose(spun, 0.0, atol=1e-6)
    assert_allclose(turned, across(pull, view.velocity), atol=1e-6)


def test_an_inertial_spin_relaxes_its_spin_at_the_friction_over_the_inertia():
    """
    Asserts that a spin with no pull and no force decays at `friction /
    inertia_s` and turns the velocity at that spin.
    """
    view         = viewed([[10.0, 0.0, 0.0]], spin=array([0.0, 0.0, 0.2]))
    turned, spun = InertialSpin(friction=0.5, inertia_s=2.0).steered(zeros(3), view)

    assert_allclose(spun, [0.0, 0.0, -0.05], atol=1e-6)
    assert_allclose(turned, [0.0, 2.0, 0.0], atol=1e-6)


ZIG = Zig(
    accel_m_s2   = 2.0,
    back_s       = 1.0,
    branching    = 1.0,
    cue_s        = 0.5,
    reaction_s   = 1.5,
    refractory_s = 3.0,
    side_s       = 1.0
)
"""
The zig whose push lasts from a countdown of 5 s to one of 3 s, its side
half from 5 s to 4 s.
"""


@mark.parametrize(
    ("force", "expected"),
    [
        param((4.5, 1.0, 0.0), (0.0, 2.0, 0.0), id="side"),
        param((4.5, -1.0, 0.0), (0.0, -2.0, 0.0), id="side-to-the-right"),
        param((3.5, 1.0, 0.0), (0.0, -2.0, 0.0), id="back"),
        param((6.0, 1.0, 0.0), (0.0, 0.0, 0.0), id="waiting"),
        param((2.0, 1.0, 0.0), (0.0, 0.0, 0.0), id="refractory"),
        param((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), id="resting")
    ]
)
def test_a_zig_pushes_to_its_side_and_back_across_the_heading(
    expected : tuple[float, float, float],
    force    : tuple[float, float, float]
):
    """
    Asserts that a zig pushes a drone flying east toward its side for
    `side_s` and away from it for `back_s`, and adds nothing through the
    wait before the zig and the refractory time after it.
    """
    assert_allclose(ZIG(viewed([[10.0, 0.0, 0.0]], force=array(force))), expected)


@mark.parametrize(
    ("force", "forces", "turn", "draw", "expected"),
    [
        param(
            (0.0, 0.0, 0.0),
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            (0.0, -2.0, 0.0),
            0.0,
            (6.5, -1.0, 0.0),
            id = "walled"
        ),
        param(
            (0.0, 0.0, 0.0),
            [[4.5, -1.0, 0.0], [0.0, 0.0, 0.0]],
            (0.0, 0.0, 0.0),
            0.0,
            (6.0, -1.0, 0.0),
            id = "copied"
        ),
        param(
            (0.0, 0.0, 0.0),
            [[4.5, -1.0, 0.0], [4.5, 1.0, 0.0]],
            (0.0, 0.0, 0.0),
            0.0,
            (6.0, 1.0, 0.0),
            id = "tied"
        ),
        param(
            (0.0, 0.0, 0.0),
            [[4.5, -1.0, 0.0], [0.0, 0.0, 0.0]],
            (0.0, 0.0, 0.0),
            0.999,
            (0.0, 0.0, 0.0),
            id = "uncaught"
        ),
        param(
            (0.0, 0.0, 0.0),
            [[4.5, -1.0, 0.0], [0.0, 0.0, 0.0]],
            (0.0, 1.9, 1.0),
            0.999,
            (0.0, 0.0, 0.0),
            id = "turned-short-of-the-zig"
        ),
        param(
            (2.0, 1.0, 0.0),
            [[4.5, -1.0, 0.0], [0.0, 0.0, 0.0]],
            (0.0, -2.0, 0.0),
            0.0,
            (1.9, 1.0, 0.0),
            id = "busy"
        ),
        param(
            (0.05, 1.0, 0.0),
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            (0.0, 0.0, 0.0),
            0.0,
            (0.0, 1.0, 0.0),
            id = "settling"
        )
    ]
)
def test_a_zig_starts_at_the_rim_or_from_a_zigging_neighbor(
    draw     : float,
    expected : tuple[float, float, float],
    force    : tuple[float, float, float],
    forces   : list[list[float]],
    turn     : tuple[float, float, float]
):
    """
    Asserts that a resting drone starts its zig away from the rim once the
    roost turns it as hard as the zig would, after its reaction time, or
    copies a zigging neighbor's side after its reaction time and the cue's
    less the radio's delay where the draw falls below the chance, and that a
    drone already counting down counts down by the step.
    """
    assert_allclose(
        ZIG.excited(
            delay_s     = 1.0,
            draw        = array(draw),
            observation = viewed(
                [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0]],
                force  = array(force),
                forces = array(forces)
            ),
            step_s = 0.1,
            turn   = array(turn)
        ),
        expected,
        atol = 1e-6
    )


def test_an_inertial_spin_turns_the_velocity_by_the_other_slots_directly():
    """
    Asserts that the other slots' force turns a drone holding no spin and no
    pull by the part of the force across its velocity, and drives no spin.
    """
    force        = array([2.0, 0.5, -0.2])
    turned, spun = InertialSpin().steered(force, viewed([[10.0, 0.0, 0.0]]))

    assert_allclose(turned, [0.0, 0.5, -0.2], atol=1e-6)
    assert_allclose(spun, 0.0, atol=1e-6)


@mark.parametrize(("margin", "copied"), [(-1e-4, True), (1e-4, False)])
def test_one_zigging_neighbor_sets_a_drone_off_at_the_branching_ratio_over_the_count(
    copied : bool,
    margin : float
):
    """
    Asserts that one zigging neighbor among seven sets a resting drone off
    within one whole zig with the chance `branching` over seven.
    """
    result = ZIG.excited(
        delay_s     = 0.0,
        draw        = array(1.0 / 7 + margin),
        observation = viewed(
            [[10.0, float(rank), 0.0] for rank in range(7)],
            forces = array([[4.5, 1.0, 0.0]] + [[0.0, 0.0, 0.0]] * 6)
        ),
        step_s = ZIG.side_s + ZIG.back_s,
        turn   = array([0.0, 0.0, 0.0])
    )

    assert bool(result[0] > 0) is copied


@mark.parametrize(
    ("offsets", "forces"),
    [
        param(
            [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
            [[4.5, 1.0, 0.0], [0.0, 0.0, 0.0]],
            id = "unfilled-rank"
        ),
        param(
            [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0]],
            [[6.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
            id = "waiting-neighbor"
        ),
        param(
            [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0]],
            [[2.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
            id = "refractory-neighbor"
        )
    ]
)
def test_a_zig_copies_no_neighbor_short_of_its_push(
    forces  : list[list[float]],
    offsets : list[list[float]]
):
    """
    Asserts that a rank no sender fills, a neighbor waiting to zig, and a
    neighbor in its refractory time set no drone off.
    """
    assert_allclose(
        ZIG.excited(
            delay_s     = 0.0,
            draw        = array(0.0),
            observation = viewed(
                offsets,
                force  = array([0.0, 0.0, 0.0]),
                forces = array(forces)
            ),
            step_s = 0.1,
            turn   = array([0.0, 0.0, 0.0])
        ),
        0.0
    )


@mark.parametrize(
    ("position", "velocity", "expected"),
    [
        param(
            (1000.0, 1500.0, 150.0),
            (10.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            id = "inside-free-disk"
        ),
        param(
            (2500.0, 1000.0, 150.0),
            (0.0, 10.0, 0.0),
            (-5.0 / 1.25**0.5, 0.0, 0.0),
            id = "outside-ccw-orbit"
        ),
        param(
            (2500.0, 1000.0, 150.0),
            (10.0, 0.0, 0.0),
            (0.0, 5.0 / 2**0.5, 0.0),
            id = "outside-radial-outward"
        ),
        param(
            (2500.0, 1000.0, 150.0),
            (-10.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            id = "outside-radial-inward"
        ),
        param(
            (1000.0, 1768.0, 150.0),
            (0.0, 10.0, 0.0),
            (-1.25 / 2**0.5, 0.0, 0.0),
            id = "midpoint-of-orbital-annulus"
        ),
        param(
            (1000.0, 1060.0, 150.0),
            (60.0, 0.0, 0.0),
            (0.0, -5.0 / 1.25**0.5, 0.0),
            id = "past-the-turning-reach"
        )
    ]
)
def test_home_orbits_coherently_outside_its_inner_free_disk(
    expected : tuple[float, float, float],
    position : tuple[float, float, float],
    velocity : tuple[float, float, float]
):
    """
    Asserts that the roost leaves a drone horizontally free inside its inner
    free disk, ramps a chiral inward-orbital acceleration quadratically
    across the outer annulus up to `bound_m_s2` at and beyond the turning
    radius, and removes tangential swirl for a drone already returning
    radially inward.
    """
    assert_allclose(
        Home()(viewed([[1.0, 0.0, 0.0]], velocity=velocity, position=array(position))),
        expected,
        atol = 1e-4,
        rtol = 1e-4
    )


def test_home_banks_both_sides_of_a_radial_approach_in_one_direction():
    """
    Asserts that two drones approaching the western rim slightly north
    and slightly south of the exact radial axis both bank southward
    (counterclockwise) with matching sign rather than flipping across the
    axis and bisecting the flock.
    """
    home  = Home()
    north = home(
        viewed(
            [[1.0, 0.0, 0.0]],
            velocity = (-10.0, 0.0, 0.0),
            position = array([200.0, 1015.0, 150.0])
        )
    )
    south = home(
        viewed(
            [[1.0, 0.0, 0.0]],
            velocity = (-10.0, 0.0, 0.0),
            position = array([200.0, 985.0, 150.0])
        )
    )

    assert float(north[1]) < -0.5
    assert float(south[1]) < -0.5
    assert_allclose(north[1], south[1], rtol=0.05)


def test_home_defaults_to_the_launch_s_center():
    """
    Asserts that the roost's disk sits by default on the launch's center,
    east and north, and its band at no height of its own, which the launch's
    height fills.
    """
    home = Home()

    assert home.center_m == Plan().center_m[:2]
    assert home.height_m is None


def test_home_returns_a_lifted_drone_to_its_band_without_passing_its_top():
    """
    Asserts that a drone the roost alone moves, lifted 30 m above the top
    of the roost's band at the drone scale, settles back to within a meter
    of it in ten minutes without ever falling below it, the pull setting the
    rate of the command and the velocity following the command through the
    plant's lag, as a flight steps them.
    """
    plant = Plant()
    roost = Composite.from_settings(Settings()).roost
    top   = roost.height_m + roost.band_m / 2
    alone = viewed([[1.0, 0.0, 0.0]])

    def step(state: Array, *_: None) -> tuple[Array, Array]:
        """
        Advances the height, the commanded climb, and the climb by a tenth
        of a second under the roost's vertical pull.
        """
        height, command, climb = state
        pull = roost.vertical(
            tree_at(
                lambda seen: (seen.position, seen.velocity),
                alone,
                (array([1000.0, 1000.0, height]), array([10.0, 0.0, climb]))
            )
        )
        rate = plant.tracked(array([10.0, 0.0, command]), array([10.0, 0.0, climb]))
        return (
            array([height + climb * 0.1, command + pull * 0.1, climb + rate[2] * 0.1]),
            height
        )

    _, heights = lax.scan(
        step, array([top + 30.0, 0.0, 0.0]), length=6000
    )

    assert heights.min() >= top - 1e-3
    assert_allclose(heights[-1], top, atol=1.0)


@mark.parametrize(
    ("height", "climb", "updraft", "expected"),
    [
        param(100.0, 2.0, 0.0, -2.0, id="climbing"),
        param(102.0, 0.0, 0.0, 0.0, id="at-the-band-s-top"),
        param(98.0, 0.0, 0.0, 0.0, id="at-the-band-s-foot"),
        param(106.0, 0.0, 0.0, -1.0, id="above"),
        param(101.0, 0.0, 1.5, -1.5, id="lifted-inside-the-band"),
        param(94.0, -1.0, 0.0, 2.0, id="below-and-sinking")
    ]
)
def test_home_pulls_a_drone_back_to_its_band_and_damps_its_climb(
    climb    : float,
    expected : float,
    height   : float,
    updraft  : float
):
    """
    Asserts that the roost pulls a drone toward its band by the stiffness
    times the height outside it, leaving one inside the band free, and
    against its climb over the ground, the wind's included, by twice the
    stiffness's square root, inside the band and out.
    """
    assert_allclose(
        Home(band_m=4.0, height_m=100.0, stiffness_per_s2=0.25)(
            viewed(
                [[1.0, 0.0, 0.0]],
                velocity = (10.0, 0.0, climb),
                air      = {"excess": array(0.0), "u": array(0.0), "v": array(0.0)}
                | {"w": array(updraft)},
                position = array([1000.0, 1000.0, height])
            )
        )[2],
        expected,
        atol = 1e-6
    )


@mark.parametrize(
    ("height", "expected"),
    [param(100.0, 0.0, id="at-the-height"), param(104.0, -1.0, id="above")]
)
def test_home_without_a_band_pulls_by_the_full_height_away(
    expected : float,
    height   : float
):
    """
    Asserts that a roost whose band has no depth pulls a level drone toward
    its height by the stiffness times the whole height away, as the starling
    model's roost term does.
    """
    assert_allclose(
        Home(band_m=0.0, height_m=100.0, stiffness_per_s2=0.25)(
            viewed(
                [[1.0, 0.0, 0.0]],
                velocity = (10.0, 0.0, 0.0),
                air      = {"excess": array(0.0), "u": array(0.0), "v": array(0.0)}
                | {"w": array(0.0)},
                position = array([1000.0, 1000.0, height])
            )
        )[2],
        expected,
        atol = 1e-6
    )


def test_inertial_spin_and_quartic_defaults_match_the_three_dimensional_dispersion():
    """
    Asserts that `InertialSpin` and its subclasses default to the
    three-dimensional spin inertia `7 * 0.904 * 1.264**2 / (6 * 30**2)` and
    that `Quartic` carries its calibrated soliton defaults.
    """
    expected_inertia = 7 * 0.904 * 1.264**2 / (6 * 30**2)

    for heading in (InertialSpin(), Conserved(), Nonmutual(), Quartic()):
        assert_allclose(heading.inertia_s, expected_inertia, rtol=2e-3)

    assert_allclose(Quartic().friction, 0.08)
    assert_allclose(Quartic().quartic, 35.0)


@mark.parametrize(
    ("component", "expected"),
    [
        param(
            Anisotropic(across=1.0, coupling_per_s=2.0),
            Anisotropic(across=1.0, coupling_per_s=0.5),
            id = "anisotropic"
        ),
        param(
            Constant(coupling_per_s=2.0),
            Constant(coupling_per_s=0.5),
            id = "constant"
        ),
        param(
            Metric(coupling_per_s=2.0, onset_k=5.0, range_m=10.0),
            Metric(coupling_per_s=0.5, onset_k=5.0, range_m=40.0),
            id = "metric"
        ),
        param(
            Weighted(coupling_per_s=2.0, range_m=10.0),
            Weighted(coupling_per_s=0.5, range_m=40.0),
            id = "weighted"
        ),
        param(
            HardSphere(sphere_m=0.5, spread_m=1.0, weight_m_s2=8.0),
            HardSphere(sphere_m=2.0, spread_m=4.0, weight_m_s2=2.0),
            id = "hard-sphere"
        ),
        param(
            Centered(blind_deg=90.0, sphere_m=0.5, weight_m_s2=8.0),
            Centered(blind_deg=90.0, sphere_m=2.0, weight_m_s2=2.0),
            id = "centered"
        ),
        param(
            Centroid(stiffness_per_s2=8.0),
            Centroid(stiffness_per_s2=0.5),
            id = "centroid"
        ),
        param(
            Elastic(rest_m=5.0, stiffness_per_s2=8.0),
            Elastic(rest_m=20.0, stiffness_per_s2=0.5),
            id = "elastic"
        ),
        param(
            Fitted(
                bearing          = 0.5,
                range_m          = 10.0,
                rest_m           = 5.0,
                stiffness_per_s2 = 8.0
            ),
            Fitted(
                bearing          = 0.5,
                range_m          = 40.0,
                rest_m           = 20.0,
                stiffness_per_s2 = 0.5
            ),
            id = "fitted"
        ),
        param(Consensus(), Consensus(), id="consensus"),
        param(Cruise(relaxation_s=1.0), Cruise(relaxation_s=4.0), id="cruise"),
        param(
            Home(band_m=2.0, stiffness_per_s2=8.0),
            Home(band_m=8.0, stiffness_per_s2=0.5),
            id = "home"
        ),
        param(
            Intrinsic(copying_per_s=2.0, spontaneous=4.0),
            Intrinsic(copying_per_s=0.5, spontaneous=2.0),
            id = "intrinsic"
        ),
        param(
            Persistent(persistence_s=1.0, strength_m_s2=8.0),
            Persistent(persistence_s=4.0, strength_m_s2=2.0),
            id = "persistent"
        ),
        param(
            Projection(
                edge_m_s2         = 8.0,
                homeostasis_m_s2  = 40.0,
                opacity_scale     = 3.0,
                radius_m          = 0.25,
                target_visibility = 0.44
            ),
            Projection(
                edge_m_s2         = 2.0,
                homeostasis_m_s2  = 10.0,
                opacity_scale     = 3.0,
                radius_m          = 1.0,
                target_visibility = 0.44
            ),
            id = "projection"
        ),
        param(
            Vectorial(amplitude=4.0, floor=0.3),
            Vectorial(amplitude=2.0, floor=0.3),
            id = "vectorial"
        ),
        param(White(amplitude=4.0), White(amplitude=2.0), id="white"),
        param(
            Zig(
                accel_m_s2   = 8.0,
                amplitude    = 4.0,
                back_s       = 0.5,
                cue_s        = 0.25,
                reaction_s   = 0.5,
                refractory_s = 1.0,
                side_s       = 0.25
            ),
            Zig(
                accel_m_s2   = 2.0,
                amplitude    = 2.0,
                back_s       = 2.0,
                cue_s        = 1.0,
                reaction_s   = 2.0,
                refractory_s = 4.0,
                side_s       = 1.0
            ),
            id = "zig"
        ),
        param(
            InertialSpin(friction=0.3, inertia_s=0.5),
            InertialSpin(friction=0.3, inertia_s=2.0),
            id = "inertial-spin"
        ),
        param(
            Conserved(friction=0.3, inertia_s=0.5),
            Conserved(friction=0.3, inertia_s=2.0),
            id = "conserved"
        ),
        param(
            Quartic(friction=0.08, inertia_s=0.5, quartic=35.0),
            Quartic(friction=0.08, inertia_s=2.0, quartic=35.0),
            id = "quartic"
        ),
        param(
            Salient(coupling_per_s=0.8, lag_s=0.5),
            Salient(coupling_per_s=0.2, lag_s=0.5),
            id = "salient"
        ),
        param(
            Marginal(amplitude=4.0, confinement_per_s=2.0),
            Marginal(amplitude=2.0, confinement_per_s=0.5),
            id = "marginal"
        ),
        param(Overdamped(), Overdamped(), id="overdamped"),
        param(Rising(bound_m_s2=5.0), Rising(bound_m_s2=5.0), id="rising")
    ]
)
def test_each_slot_carried_to_a_flock_four_times_the_size_scales_its_values(
    component : Component,
    expected  : Component
):
    """
    Asserts that each slot holding a starling flock's values multiplies its
    lengths and times by the factor, divides its accelerations and rates by
    it, its stiffness by its square, and its noise by its square root.
    """
    assert_allclose(tree.leaves(component.scaled(4.0)), tree.leaves(expected))


def test_projection_stays_finite_for_far_empty_and_overlapping_senders():
    """
    Asserts that `Projection` returns finite accelerations for distant
    senders where `d / radius_m` exceeds float32 cancellation thresholds,
    for an empty sender table, and for an overlapping sender at zero offset,
    and that `fibonacci_sphere` rejects odd or non-positive ray counts.
    """
    projection = Projection()
    overlap    = projection(viewed([[0.0, 0.0, 0.0]]))
    empty      = projection(
        tree_at(
            lambda seen: (seen.heard_distances, seen.heard_offsets),
            viewed([[1.0, 0.0, 0.0]]),
            (zeros(0), zeros((0, 3)))
        )
    )

    assert isfinite(projection(viewed([[2000.0, 0.0, 0.0]]))).all()
    assert isfinite(projection.scaled(34.36)(viewed([[1e5, 0.0, 0.0]]))).all()
    assert isfinite(overlap).all()
    assert isfinite(empty).all()
    assert_allclose(overlap, 0.0)
    assert_allclose(empty, 0.0)
    for bad in (0, -4, 63):
        with raises(ValueError):
            fibonacci_sphere(bad)


def test_projection_steers_toward_silhouette_edges_and_regulates_opacity():
    """
    Asserts that `Projection` pulls a sparse peripheral drone inward toward
    a single neighbor or one-sided flock silhouette, cancels on a symmetric
    shell, and reverses its homeostatic term outward when local visibility
    drops below `target_visibility`.
    """
    projection = Projection()
    alone      = projection(viewed([[1.0, 0.0, 0.0]]))
    assert float(alone[0]) > 0.0
    assert float(unit(alone)[0]) > 0.99

    symmetric = projection(
        viewed(
            [
                [1.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, -1.0]
            ]
        )
    )
    assert float(linalg.norm(symmetric)) < 0.02 * float(linalg.norm(alone))

    pure_homeostasis = Projection(
        edge_m_s2         = 0.0,
        homeostasis_m_s2  = 40.0,
        target_visibility = 0.5
    )
    sparse_border = pure_homeostasis(
        viewed([[1.2, 0.2, 0.0], [1.2, -0.2, 0.0], [1.2, 0.0, 0.2]])
    )
    dense_core = pure_homeostasis(
        viewed(
            [
                [0.35, 0.0, 0.0],
                [0.35, 0.15, 0.0],
                [0.35, -0.15, 0.0],
                [0.35, 0.0, 0.15],
                [0.35, 0.0, -0.15],
                [0.0, 0.35, 0.0],
                [0.0, -0.35, 0.0],
                [0.0, 0.0, 0.35],
                [0.0, 0.0, -0.35],
                [-0.6, 0.0, 0.0]
            ]
        )
    )
    assert float(sparse_border[0]) > 0.0
    assert float(dense_core[0]) < 0.0
