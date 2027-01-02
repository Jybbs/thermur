"""
Pins `Plan`, meaning the bounds holding a flight's statistics inside it, the
counts it derives from its length and its step, and the launch it draws.
"""

from common.drones   import short
from jax             import lax, vmap
from jax.numpy       import arccos, array, asarray, cos, deg2rad, linalg, sin, sqrt
from jax.random      import key, normal, split
from math            import pi
from numpy           import arange, vectorize
from numpy.testing   import assert_allclose
from pydantic        import ValidationError
from pytest          import mark, param, raises
from scipy.integrate import quad
from scipy.spatial   import KDTree
from scipy.stats     import kstest
from types           import MappingProxyType

from thermur.controller.components import Home
from thermur.metrics.schemas       import Plan


@mark.parametrize(
    ("changes", "match"),
    [
        param({"drones": 7}, "too few drones for 7 neighbors", id="outnumbered"),
        param(
            {"settled_s": 1.6},
            "`settled_s \\+ turning_window_s` of 2.1 s reaches past",
            id = "settled"
        ),
        param(
            {"turn_at_s": 2.0, "turn_deg": 30.0},
            "`turn_at_s` of 2 s reaches past the last frame at 2 s",
            id = "turn"
        ),
        param(
            {"turn_at_s": 0.05, "turn_deg": 30.0},
            "`turn_at_s` of 0.05 s starts before the first frame at 0.1 s",
            id = "early-turn"
        )
    ]
)
def test_a_plan_whose_statistics_read_past_its_flight_is_refused(
    changes : dict[str, float],
    match   : str
):
    """
    Asserts that a plan is refused where its flock holds no more drones than
    a drone has neighbors, or where the settled window or the first drone's
    turn reaches past the last kept frame, naming the value at fault.
    """
    with raises(ValidationError, match=match):
        short(**changes)


def test_a_changed_cruise_speed_refills_the_reach():
    """
    Asserts that `changed` refills the `reach_m` a plan filled from its
    cruise speed where it is given a new cruise speed, and keeps a `reach_m`
    it is given.
    """
    plan = short()

    assert plan.changed(cruise_m_s=15.0).reach_m == Plan(cruise_m_s=15.0).reach_m
    assert plan.changed(cruise_m_s=15.0, reach_m=200.0).reach_m == 200.0
    assert Plan(reach_m=500.0).changed(cruise_m_s=12.0).reach_m == 500.0
    assert Plan(reach_m=960.0).changed(cruise_m_s=15.0).reach_m == 960.0
    assert plan.changed(drones=20).changed(cruise_m_s=15.0).reach_m == 910.0


def test_a_changed_plan_is_validated_as_a_new_one_is():
    """
    Asserts that `changed` carries each change it is given and refuses one
    that a new plan refuses, where `model_copy` keeps it unchecked.
    """
    plan = short()

    assert plan.changed(drones=20).drones == 20
    with raises(ValidationError, match="too few drones"):
        plan.changed(drones=3)


def test_a_flock_of_100_launches_at_the_center_s_height_as_drawn():
    """
    Asserts that a flock of 100 launches at the height `center_m` sets with
    every drone of 256 launches above the ground, so neither the raised
    height nor the hold at the ground moves a drone off its draw.
    """
    plan = Plan(drones=100, uniform=True)

    assert plan.height_m == plan.center_m[2]
    assert vmap(plan.launched)(split(key(plan.seed), 256)).positions[..., 2].min() > 0


def test_a_flock_of_2000_launches_above_the_ground():
    """
    Asserts that a flock of 2000 launches its center `clearance_sd`
    deviations of the reference cloud's depth above the ground, past the
    height `center_m` sets, and that every drone of 32 launches starts
    above the ground, inside the uniform cloud's vertical semi-axis of that
    center, each commanding the velocity it launches at.
    """
    plan     = Plan(drones=2000, uniform=True)
    launches = lax.map(plan.launched, split(key(plan.seed), 32))
    heights  = launches.positions[..., 2]
    semiaxis = plan.depth_m * plan.launch_m / plan.spacing_m

    assert plan.height_m == plan.clearance_sd * plan.depth_m > plan.center_m[2]
    assert_allclose(heights.mean(), plan.height_m, rtol=1e-2)
    assert_allclose(
        abs(heights - plan.height_m).max(),
        semiaxis,
        rtol = 1e-2
    )
    assert plan.height_m > semiaxis
    assert (launches.commands == launches.velocities).all()


def test_a_launch_climbs_from_where_it_is_drawn_under_the_ground():
    """
    Asserts that a launch whose uniform cloud reaches below the ground sets
    each drone drawn there on the ground, climbing, and none under it.
    """
    plan = Plan(
        clearance_sd = 1.0,
        drones       = 200,
        spacing_m    = 80.0,
        uniform      = True
    )
    flock   = plan.launched(key(plan.seed))
    heights = flock.positions[:, 2]

    assert plan.height_m == plan.center_m[2]
    assert (heights == 0).any()
    assert (flock.velocities[heights == 0, 2] > 0).all()
    assert (heights >= 0).all()


@mark.parametrize("sparseness_m", [(0.63, 0.78), (0.7, 0.7), (0.5, 1.0)])
def test_a_launch_s_density_falls_from_its_border_as_the_inverse_cube_of_sparseness(
    sparseness_m: tuple[float, float]
):
    """
    Asserts that a launch of 2,000 drones holding none clear of another sets
    each inside the ellipsoid holding `launch_m` cubed for each drone, the
    share within each radius being that of a density falling as the inverse
    cube of a nearest-neighbor distance running linearly from the border to
    the center, so equal distances fill the ellipsoid uniformly.
    """
    plan = Plan(
        drones       = 2000,
        exclusion_m  = 0.0,
        sparseness_m = sparseness_m,
        uniform      = True
    )
    lengths  = asarray(plan.axes) / asarray(plan.axes).prod() ** (1 / 3)
    semiaxes = lengths * plan.launch_m * (3 * plan.drones / (4 * pi)) ** (1 / 3)
    offsets  = plan.launched(key(plan.seed)).positions - asarray(
        (*plan.center_m[:2], plan.height_m)
    )
    radii          = linalg.norm(offsets / semiaxes, axis=-1)
    border, center = sparseness_m

    def density(radius: float) -> float:
        """
        Weighs a shell of the ball by its volume and its density.
        """
        return radius**2 / (center - (center - border) * radius) ** 3

    whole = quad(density, 0.0, 1.0)[0]

    @vectorize
    def within(reach: float) -> float:
        """
        Integrates the share of drones inside a radius of `reach`.
        """
        return quad(density, 0.0, min(reach, 1.0))[0] / whole

    assert radii.max() <= 1 + 1e-5
    assert kstest(asarray(radii), within).pvalue > 0.05


@mark.parametrize("stretch", [1.0, 1.75])
def test_a_launch_holds_its_drones_clear_of_one_another_farther_along_the_course(
    stretch: float
):
    """
    Asserts that no two drones of a launch start nearer than `exclusion_m`
    scaled by `similarity`, measuring the gap along the course at its length
    over `stretch`, and that the nearest pair sits at that distance.
    """
    plan      = Plan(drones=1000, stretch=stretch, uniform=True)
    positions = asarray(plan.launched(key(plan.seed)).positions)
    scaled    = positions / asarray([stretch, 1.0, 1.0])
    gaps      = KDTree(scaled).query(scaled, 2)[0][:, 1]
    clear_m   = plan.similarity * plan.exclusion_m

    assert_allclose(clear_m, 13.07, atol=0.01)
    assert clear_m * (1 - 1e-4) <= gaps.min() < 1.02 * clear_m


def test_a_launch_flies_the_course_at_the_cruise_in_a_cloud_about_its_center():
    """
    Asserts that a launch holds every drone at the cruise speed and no
    force, scatters no heading at a zero `scatter_deg`, centers its cloud
    near `center_m` at `height_m`, and draws the same cloud from the same
    key.
    """
    plan   = short(drones=400, scatter_deg=0.0)
    flock  = plan.launched(key(3))
    spread = flock.positions.std(0)

    assert_allclose((flock.velocities**2).sum(-1), 100.0, rtol=1e-5)
    assert_allclose(flock.velocities, array([[-10.0, 0.0, 0.0]] * 400), atol=1e-5)
    assert_allclose(flock.forces, 0.0)
    assert_allclose(
        flock.positions.mean(0),
        (*plan.center_m[:2], plan.height_m),
        atol = 10.0
    )
    assert spread[0] > spread[1] > spread[2]
    assert_allclose(plan.launched(key(3)).positions, flock.positions)


def test_a_launch_holds_fewer_nearest_neighbors_ahead_and_astern_than_abeam():
    """
    Asserts that, over eight launches of 1,000 drones, fewer drones hold
    their nearest neighbor within 30 degrees of the course than within 30
    degrees of either horizontal direction across it.
    """
    plan     = Plan(drones=1000, uniform=True)
    launches = lax.map(plan.launched, split(key(plan.seed), 8)).positions
    bearings = []
    for positions in asarray(launches):
        bearing = positions[KDTree(positions).query(positions, 2)[1][:, 1]] - positions
        bearings.append(bearing / linalg.norm(bearing, axis=-1, keepdims=True))
    along, across = abs(asarray(bearings))[..., :2].reshape(-1, 2).T

    assert (along > cos(deg2rad(30.0))).sum() < 0.9 * (across > cos(
        deg2rad(30.0)
    )).sum()


def test_a_launch_reads_the_validated_speed_from_any_mapping():
    """
    Asserts that a speed read as text sets the reach, including when the
    mapping is read-only or sets the reach to `None`.
    """
    assert Plan.model_validate({"cruise_m_s": "12.0"}).reach_m == 942.4
    assert Plan.model_validate(MappingProxyType({"cruise_m_s": 15})).reach_m == 910.0
    assert Plan(cruise_m_s=15.0, reach_m=None).reach_m == 910.0
    with raises(ValidationError):
        Plan.model_validate({"cruise_m_s": "unknown"})
    with raises(ValidationError):
        Plan(cruise_m_s=50.0)


def test_a_launch_scales_the_starlings_by_the_reference_cloud_s_spacing():
    """
    Asserts that the plan's similarity is the reference cloud's nearest-
    neighbor distance over the starling flock's, doubling with the spacing.
    """
    plan = Plan(spacing_m=15.0, starling_m=0.5)

    assert_allclose(plan.similarity, plan.nearest_m / 0.5)
    assert_allclose(
        Plan(spacing_m=30.0, starling_m=0.5).similarity,
        2 * plan.similarity
    )


def test_a_launch_scatters_each_heading_about_the_course_by_scatter_deg():
    """
    Asserts that a launch at a `scatter_deg` of 10 tilts each heading off
    the course by a root-mean-square angle near 10 degrees times the root of
    two, the two axes across the course each drawing that spread.
    """
    velocities = short(drones=400, scatter_deg=10.0).launched(key(3)).velocities

    assert_allclose(
        sqrt((arccos(-velocities[:, 0] / 10.0) ** 2).mean()),
        deg2rad(10.0) * sqrt(2.0),
        rtol = 0.1
    )


def test_a_launch_short_of_clear_candidates_fills_out_in_the_order_drawn():
    """
    Asserts that a launch of 64 drones whose clear distance spans its whole
    cloud, where the first candidate alone stands clear, fills out with the
    candidates drawn after it in their order, the 64 drones a launch holding
    none clear of another takes.
    """
    crowded = Plan(drones=64, exclusion_m=1000.0, uniform=True)
    drawn   = crowded.changed(exclusion_m=0.0)

    assert_allclose(
        crowded.launched(key(crowded.seed)).positions,
        drawn.launched(key(crowded.seed)).positions
    )


def test_a_launch_stays_within_reach_m_of_its_center():
    """
    Asserts that a flock of 2,000 with a `reach_m` of 200 launches no drone
    farther than that from the center horizontally, and some on the circle,
    the draw's tail clipped to it.
    """
    plan    = Plan(drones=2000, reach_m=200.0, uniform=True)
    offsets = plan.launched(key(plan.seed)).positions[:, :2] - asarray(
        plan.center_m[:2]
    )
    reached = linalg.norm(offsets, axis=-1)

    assert reached.max() <= plan.reach_m * (1 + 1e-6)
    assert (reached > plan.reach_m * (1 - 1e-6)).any()


def test_a_plan_counts_its_steps_and_frames_from_its_length():
    """
    Asserts that a plan counts its integrator's steps and its kept frames
    from its length, its step, and the steps between two frames, the time
    of each frame, a span of seconds in frames and its turning window in at
    least one, and reads its turn in radians.
    """
    plan = short(turn_deg=90.0, turning_deg_s=180.0)

    assert (plan.steps, plan.frames) == (100, 20)
    assert plan.frame_s == 0.1
    assert (plan.framed(0.26), plan.window) == (3, 5)
    assert_allclose(plan.times[[0, -1]], (0.1, 2.0))
    assert short(turning_window_s=0.04).window == 1
    assert_allclose((plan.turn_rad, plan.turning_rad_s), (1.5707963, 3.1415927))


def test_a_plan_reaches_the_roost_radius_less_its_turning_distance():
    """
    Asserts that a plan leaving `reach_m` unset reaches the roost's radius
    less twice the cruise speed squared over its bound, from the cruise
    speed it is given.
    """
    disk = Home()

    assert Plan().reach_m == disk.radius_m - 2 * Plan().cruise_m_s**2 / disk.bound_m_s2
    assert Plan(cruise_m_s=15.0).reach_m == (
        disk.radius_m - 2 * 15.0**2 / disk.bound_m_s2
    )


def test_a_plan_s_launch_ellipsoid_holds_its_launch_spacing_cubed_per_drone():
    """
    Asserts that the semi-axes of a cloud filled uniformly, each the root of
    five times its standard deviation, hold `launch_m` cubed for each drone,
    in the proportions `axes` sets.
    """
    plan = Plan(
        drones       = 4000,
        exclusion_m  = 0.0,
        spacing_m    = 10.0,
        sparseness_m = (0.7, 0.7),
        uniform      = True
    )
    semiaxes = sqrt(5.0) * plan.launched(key(0)).positions.std(0)

    assert_allclose(4 / 3 * pi * semiaxes.prod(), 4000 * plan.launch_m**3, rtol=0.05)
    assert_allclose(semiaxes / semiaxes[2], (5.6, 2.8, 1.0), rtol=0.05)


@mark.parametrize(
    ("drones", "semiaxis_m"),
    [param(1000, 515.0, id="1000"), param(2000, 649.0, id="2000")]
)
def test_a_launch_s_horizontal_semiaxis_stays_inside_its_reach(
    drones     : int,
    semiaxis_m : float
):
    """
    Asserts that the uniform cloud's horizontal semi-axis, about 515 m at
    1,000 drones and 649 m at 2,000, holds every drone of a launch inside
    it, short of the default `reach_m` the draw is clipped to.
    """
    plan    = Plan(drones=drones, uniform=True)
    offsets = plan.launched(key(plan.seed)).positions[:, :2] - asarray(
        plan.center_m[:2]
    )
    reached = linalg.norm(offsets, axis=-1).max()

    length = plan.axes[0] / asarray(plan.axes).prod() ** (1 / 3)

    assert_allclose(
        length * plan.launch_m * (3 * drones / (4 * pi)) ** (1 / 3),
        semiaxis_m,
        atol = 1.0
    )
    assert 0.95 * semiaxis_m < reached < semiaxis_m + 1.0 < plan.reach_m


def test_a_turn_late_in_a_plan_with_no_turn_is_kept():
    """
    Asserts that the turn's start bounds no plan whose first drone does not
    turn, so a plan with no turn reaches past its flight's end unrefused.
    """
    assert short(turn_at_s=5.0).turn_at_s == 5.0


@mark.parametrize("spacing_m", [10.0, 15.0, 25.0])
@mark.parametrize("drones", [30, 100, 200, 1000, 4000])
def test_the_default_launch_spacing_is_the_starling_flock_s_at_the_drones_scale(
    drones    : int,
    spacing_m : float
):
    """
    Asserts that the default launch's spacing is 37.1 m at every flock size
    at a `spacing_m` of 15 m, in proportion to `spacing_m`, the 1.08 m a
    density of 0.8 birds per cubic meter leaves each bird times the factor
    of 34.4 the controller scales a starling flock by.
    """
    plan = Plan(drones=drones, spacing_m=spacing_m)

    assert_allclose(plan.launch_m, 37.06 * spacing_m / 15, rtol=1e-3)
    assert_allclose(plan.launch_m, plan.similarity * 0.8 ** (-1 / 3), rtol=1e-10)


def test_the_shape_frames_sit_a_shape_interval_apart_through_the_settled_flight():
    """
    Asserts that a flight of 100 s reads its shape each second from 21 s,
    the first whole second past `settled_s`, through its last frame.
    """
    plan = Plan(duration_s=100.0)

    assert_allclose(plan.times[plan.shape_frames], arange(21.0, 101.0))


@mark.parametrize(
    "axes",
    [param((5.6, 2.8, 1.0), id="flat"), param((1.0, 1.0, 1.0), id="round")]
)
def test_the_reference_cloud_keeps_the_nearest_neighbor_distance_its_density_sets(
    axes: tuple[float, float, float]
):
    """
    Asserts that a Gaussian cloud of 1000 drones at the reference cloud's
    deviations holds its drones a mean distance from their nearest neighbors
    within 3% of `nearest_m`, whatever its shape.
    """
    plan  = Plan(axes=axes, drones=1000, uniform=False)
    cloud = plan.launched(key(0)).positions

    assert_allclose(
        KDTree(cloud).query(cloud, 2)[0][:, 1].mean(),
        plan.nearest_m,
        rtol = 0.03
    )


def test_the_starling_scale_and_the_launch_height_read_the_reference_cloud():
    """
    Asserts that the plan's similarity and launch height read the Gaussian
    reference cloud at `spacing_m`, whatever density `density_per_m3` sets
    the launch at.
    """
    plan    = Plan(drones=2000)
    changed = plan.changed(density_per_m3=0.1, uniform=True)

    assert changed.launch_m > 1.9 * plan.launch_m
    assert (changed.similarity, changed.height_m) == (plan.similarity, plan.height_m)


def test_the_turned_velocity_holds_the_cruise_along_the_course_plus_the_turn():
    """
    Asserts that the first drone's velocity through its turn points the
    turn's angle counterclockwise from the course, at the cruise speed.
    """
    angle = deg2rad(180.0 + 30.0)

    assert_allclose(
        short(turn_deg=30.0).turned,
        10.0 * array([cos(angle), sin(angle), 0.0]),
        atol = 1e-6
    )


@mark.parametrize("every_s", [0.1, 0.5])
def test_a_shape_interval_within_one_frame_reads_every_settled_frame(every_s: float):
    """
    Asserts that a shape interval no longer than a kept frame reads every
    frame from `settled_s` on.
    """
    plan = Plan(duration_s=30.0, shape_every_s=every_s)

    assert_allclose(plan.times[plan.shape_frames], arange(20.5, 30.5, 0.5))


def test_the_two_launches_share_a_center_and_heading_draws():
    """
    Asserts that the Gaussian launch keeps its original draws in the course
    frame, and the uniform launch changes only the positions above ground.
    """
    plan      = Plan(course_deg=90.0, drones=100)
    seed      = key(plan.seed)
    reference = plan.launched(seed)
    launched  = plan.changed(uniform=True).launched(seed)
    drawn     = normal(split(seed)[0], (plan.drones, 3))
    offsets   = drawn * asarray(plan.axes) * plan.depth_m / plan.axes[2]
    rotated   = offsets[:, [1, 0, 2]] * asarray([-1, 1, 1])

    assert_allclose(reference.positions, asarray(plan.center_m) + rotated, atol=1e-4)
    assert_allclose(launched.velocities, reference.velocities, atol=0, rtol=0)
    assert (launched.positions != reference.positions).any()
