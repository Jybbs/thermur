"""
Pins `thermur_core.launch_flock` against `Plan.launched` across 10 seeds,
including drones clamped by `reach_m` and drones drawn below the ground.
"""

from jax.random import key as jax_key, split as jax_split
from numpy      import array_equal, asarray, float32 as np_f32
from pytest     import mark

from thermur.metrics.schemas import Plan
from thermur_core            import flight_keys, launch_flock, seed, split


@mark.parametrize(
    "overrides",
    [
        {},
        {"clearance_sd": 0.01, "reach_m": 5.0, "center_m": (1000.0, 1000.0, 1.0)}
    ],
    ids = ["default", "ground-and-reach-clamped"]
)
def test_launch_flock_matches_plan_launched_bit_for_bit(overrides: dict):
    """
    Asserts that `launch_flock` reproduces `Plan.launched`'s positions and
    velocities bit for bit across 10 seeds.
    """
    plan      = Plan(drones=100, **overrides)
    jax_seeds = jax_split(jax_key(plan.seed), 10)
    rs_seeds  = split(seed(plan.seed), 10)

    for index in range(10):
        expected         = plan.launched(jax_split(jax_seeds[index], 4)[0])
        got_pos, got_vel = launch_flock(
            flight_keys(rs_seeds[index])[0],
            plan.drones,
            list(plan.axes),
            [plan.center_m[0], plan.center_m[1], plan.height_m],
            plan.spacing_m,
            plan.reach_m,
            [plan.course_deg, plan.scatter_deg, plan.cruise_m_s]
        )

        pos = asarray(got_pos, dtype=np_f32).reshape(plan.drones, 3)
        vel = asarray(got_vel, dtype=np_f32).reshape(plan.drones, 3)

        assert array_equal(pos, asarray(expected.positions))
        assert array_equal(vel, asarray(expected.velocities))
