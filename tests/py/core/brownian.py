"""
Pins `thermur_core.BrownianTree` against `diffrax.VirtualBrownianTree`
across 10 seeds and 6,000 steps, verifying exact bit-for-bit equality and
that cached descent reproduces fresh per-step evaluation.
"""

from diffrax    import VirtualBrownianTree
from jax        import ShapeDtypeStruct, jit, lax
from jax.numpy  import arange, float32, int32
from jax.random import key as jax_key, split as jax_split
from numpy      import argwhere, asarray, float32 as np_f32

from thermur.controller.schemas import Flock
from thermur_core               import BrownianTree, flight_keys, seed, split


def test_brownian_tree_cached_descent_matches_fresh_tree():
    """
    Asserts that reusing a `BrownianTree` across consecutive steps produces
    the exact same bits as constructing a fresh tree for each step, even at
    times where `t + step_s != (step + 1) * step_s` in float32.
    """
    leaf_key = split(flight_keys(seed(0))[1], 5)[0]
    size     = 12
    step_s   = 0.02
    t1       = 120.02
    tol      = 0.005

    cached = BrownianTree(leaf_key, size, 0.0, t1, tol)
    for step in (0, 1, 2, 3, 5, 6, 7, 14, 15, 16, 127, 128, 5999):
        t0    = float(np_f32(step) * np_f32(step_s))
        t_end = float(np_f32(t0) + np_f32(step_s))
        fresh = BrownianTree(leaf_key, size, 0.0, t1, tol)
        assert cached.increment(t0, t_end) == fresh.increment(t0, t_end)


def test_brownian_tree_matches_diffrax_bit_for_bit_across_10_seeds_and_6000_steps():
    """
    Asserts that `BrownianTree.step_increments` matches
    `diffrax.VirtualBrownianTree.evaluate` bit for bit on all 6,000 steps
    of the default 120 s flight across 10 seeds, including every step where
    `t + step_s` differs from the next `t` in float32.
    """
    drones = 8
    size   = drones * 3
    steps  = 6000
    step_s = 0.02
    tol    = 0.005
    t1     = 120.0 + step_s
    leaf   = ShapeDtypeStruct((drones, 3), float32)
    shapes = Flock(
        commands   = leaf,
        forces     = leaf,
        positions  = leaf,
        spins      = leaf,
        velocities = leaf
    )

    jax_seeds = jax_split(jax_key(0), 10)
    rs_seeds  = split(seed(0), 10)
    indices   = arange(steps, dtype=int32)

    for index in range(10):
        vbt = VirtualBrownianTree(
            0.0,
            t1,
            key   = jax_split(jax_seeds[index], 4)[1],
            shape = shapes,
            tol   = tol
        )
        evaluate = jit(
            lambda idx, tree=vbt: lax.map(
                lambda i: tree.evaluate(
                    i * step_s, i * step_s + step_s
                ).commands,
                idx
            )
        )
        expected = asarray(evaluate(indices))
        got      = asarray(
            BrownianTree(
                split(flight_keys(rs_seeds[index])[1], 5)[0],
                size,
                0.0,
                t1,
                tol
            ).step_increments(step_s, 0, steps),
            dtype = np_f32
        ).reshape(steps, drones, 3)

        bad = argwhere(got != expected)
        assert not bad.size, (
            f"seed {index}: {len(bad)}/{expected.size} differ; "
            f"first={bad[0].tolist()} "
            f"got={int(got[tuple(bad[0])].view('uint32')):#010x} "
            f"want={int(expected[tuple(bad[0])].view('uint32')):#010x}"
        )
