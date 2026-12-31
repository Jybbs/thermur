"""
Pins Brownian increments across ten seeds and 6,000 steps, at shifted
origins, and on the boundaries of tree subdivisions.
"""

from hashlib       import sha256
from itertools     import pairwise
from numpy         import asarray, float32, ndarray
from numpy.testing import assert_allclose
from pytest        import mark, param, raises

from thermur_core               import BrownianTree, flight_keys, seed, split


def flight_draws(duration_s: float, index: int) -> tuple[ndarray, ndarray]:
    """
    Draws the `commands` increments of 8 drones over every 0.02 s step of a
    flight of `duration_s`, from the key at `index` of 10 split from seed 0,
    on a tree one step longer than the flight, as the flight builds it.

    Returns:
        The full path and the path split at its last step, each
        `(steps, 8, 3)` float32.
    """
    drones = 8
    step_s = 0.02
    steps  = round(duration_s / step_s)
    tol    = 0.005
    t1     = duration_s + step_s
    key    = split(flight_keys(split(seed(0), 10)[index])[1], 5)[0]
    whole  = BrownianTree(key, drones * 3, 0.0, t1, tol)
    parts  = BrownianTree(key, drones * 3, 0.0, t1, tol)
    return (
        asarray(whole.flight_increments(step_s, 0, steps), dtype=float32).reshape(
            steps,
            drones,
            3
        ),
        asarray(
            parts.flight_increments(step_s, 0, steps - 1)
            + parts.flight_increments(step_s, steps - 1, 1),
            dtype = float32
        ).reshape(steps, drones, 3)
    )


@mark.parametrize(
    ("t0", "t1", "tol"),
    [
        param(1.0, 1.0, 0.25, id="empty-interval"),
        param(2.0, 1.0, 0.25, id="reversed-interval"),
        param(0.0, 1.0, 0.0, id="zero-tol"),
        param(0.0, 1.0, 2.0**-32, id="tol-past-31-halvings")
    ]
)
def test_brownian_tree_refuses_an_interval_or_tol_it_cannot_descend(
    t0  : float,
    t1  : float,
    tol : float
):
    """
    Asserts that building a `BrownianTree` raises unless `t0` is below `t1`
    and `tol` is positive and reached within 31 halvings of the interval.
    """
    with raises(ValueError, match="t0 must be strictly less|tol must be positive"):
        BrownianTree((0, 1), 1, t0, t1, tol)


@mark.parametrize(
    ("start", "end"),
    [
        param(9.5, 10.5, id="before-t0"),
        param(10.5, 11.5, id="after-t1")
    ]
)
def test_brownian_tree_refuses_a_time_outside_its_interval(
    end   : float,
    start : float
):
    """
    Asserts that `BrownianTree.increment` raises for a time outside the
    tree's `[t0, t1]`.
    """
    with raises(ValueError, match="outside of its range"):
        BrownianTree((0, 1), 1, 10.0, 11.0, 0.25).increment(start, end)


@mark.parametrize("size", [2**64 - 1, 2**32, 2**31, 2**22])
def test_brownian_tree_refuses_oversized_draws_or_paths(size: int):
    """
    Asserts that both the draw counter and the storage across all levels
    must fit before the first draw.
    """
    with raises((ValueError, OverflowError), match="size|capacity|overflow"):
        BrownianTree((0, 1), size, 0.0, 1.0, 2.0**-31)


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
        t0    = float(float32(step) * float32(step_s))
        t_end = float(float32(t0) + float32(step_s))
        fresh = BrownianTree(leaf_key, size, 0.0, t1, tol)
        assert cached.increment(t0, t_end) == fresh.increment(t0, t_end)


def test_brownian_tree_checks_the_endpoint_in_the_path_precision():
    """
    Asserts that three tenths reach the float32 endpoint of the path.
    """
    tree = BrownianTree((0, 1), 2, 0.0, 0.3, 0.025)

    assert tree.step_increments(0.1, 2, 1) == tree.increment(0.2, 3 * 0.1)


def test_brownian_tree_checks_the_step_range_even_for_an_empty_shape():
    """
    Asserts that every step must be in range even with no output elements.
    """
    tree = BrownianTree((0, 1), 0, 0.0, 1.0, 0.25)

    assert tree.step_increments(0.25, 3, 1) == []
    with raises(ValueError, match="outside of its range"):
        tree.step_increments(0.25, 3, 2)


@mark.parametrize("size", [0, 2])
def test_brownian_tree_accepts_the_last_tenth_of_a_shifted_interval(size: int):
    """
    Asserts that nine tenths reach the endpoint even when rounding the step
    before multiplying would put the last step beyond the tree.
    """
    tree = BrownianTree((0, 1), size, 10.0, 10.9, 0.025)

    assert tree.step_increments(0.1, 8, 1) == tree.increment(10.8, 10.9)
    with raises(ValueError, match="outside of its range"):
        tree.step_increments(0.1, 8, 2)


@mark.parametrize("size", [0, 2])
def test_brownian_tree_accepts_the_endpoint_a_far_origin_rounds(size: int):
    """
    Asserts that five steps of 0.02 reach the endpoint of a tree starting at
    1e8, where float64 rounds each absolute time to a coarser spacing than
    float32 holds the offsets at, and that the step after it raises.
    """
    t0   = 1e8
    tree = BrownianTree((0, 1), size, t0, t0 + 0.1, 0.005)

    assert tree.step_increments(0.02, 4, 1) == tree.increment(
        t0 + 4 * 0.02,
        t0 + 5 * 0.02
    )
    with raises(ValueError, match="outside of its range"):
        tree.step_increments(0.02, 4, 2)


def test_brownian_tree_flies_to_its_t1_and_no_further():
    """
    Asserts that `BrownianTree.flight_increments` gives the step ending at
    `t1` and raises for the step after it.
    """
    tree = BrownianTree((0, 1), 2, 0.0, 1.0, 0.25)

    assert len(tree.flight_increments(0.25, 0, 4)) == 8
    with raises(ValueError, match="outside of its range"):
        tree.flight_increments(0.25, 0, 5)


def test_brownian_tree_float32_quarter_steps_sum_to_their_half():
    """
    Asserts that two quarter steps rounded to float32 sum to the one step of
    twice their length, so both read the same value at the midpoint.
    """
    step_s = float(float32(0.2275))
    tree   = BrownianTree((0, 1), 2, 10.0, 10.91, 0.025)

    assert_allclose(
        asarray(tree.step_increments(step_s, 0, 2)).reshape(2, 2).sum(0),
        tree.step_increments(2 * step_s, 0, 1),
        atol = 1e-5,
        rtol = 0
    )


def test_brownian_tree_keeps_the_last_step_of_a_60_s_flight():
    """
    Asserts that the last step can be read separately after 2,999 steps of
    a 60 s flight, whose last step ends at a time that dividing by the span
    and multiplying by its rounded reciprocal normalize differently.
    """
    got, want = flight_draws(60.0, 0)
    # The final command increments from diffrax.VirtualBrownianTree.evaluate.
    endpoint = [
        [0.0644228682, -0.136001602, 0.00306432252],
        [-0.0419783555, 0.198129058, 0.100901343],
        [0.250836015, -0.0957208276, 0.116531998],
        [-0.0000337093952, -0.0680887625, 0.0475875065],
        [0.162139416, 0.146896422, -0.211540774],
        [0.0538917705, -0.122369453, -0.0360810608],
        [-0.103430122, -0.0886413977, 0.0149115594],
        [0.195295155, 0.110800475, -0.00562254246]
    ]

    assert_allclose(got[-1], endpoint, atol=1e-5, rtol=0)
    assert_allclose(got, want, atol=0, rtol=0)


def test_brownian_tree_matches_the_reference_at_the_endpoint_of_a_far_origin():
    """
    Asserts that the last step of a tree starting at 1e8 matches the
    reference increment over the same absolute times.
    """
    t0   = 1e8
    tree = BrownianTree(split(seed(1), 1)[0], 2, t0, t0 + 0.1, 0.005)
    want = [0.037354507, 0.035015315]

    assert_allclose(tree.step_increments(0.02, 4, 1), want, atol=1e-5, rtol=0)


def test_brownian_tree_preserves_all_6000_steps_across_ten_seeds():
    """
    Checks every step of the default flight, including those where `t +
    step_s` differs from the next `t` in float32.
    """
    digests = (
        "7cc95a6ccf6a9abb", "751355cca346c09b", "f7826e4935cf40d1", "58718181b17b2bea",
        "c6bb8ae1fa0ca573", "6a57ab9b6064c278", "140c35b1086f0f77",
        "5fcb6faa9a46dab7", "3065726ee64f8883", "562c3c335d312e4b"
    )
    for index, digest in enumerate(digests):
        got, want = flight_draws(120.0, index)
        assert sha256(got.astype("<f4").tobytes()).hexdigest()[:16] == digest
        assert_allclose(got, want, atol=0, rtol=0)


def test_brownian_tree_refuses_a_flight_from_a_shifted_origin():
    """
    Asserts that `BrownianTree.flight_increments` raises on a tree whose
    `t0` is not zero, since the flight counts its steps from zero.
    """
    with raises(ValueError, match="t0 of zero"):
        BrownianTree((0, 1), 2, 10.0, 11.0, 0.25).flight_increments(0.25, 0, 1)


def test_brownian_tree_refuses_oversized_batches():
    """
    Asserts that the product of the step count and draw width must fit, even
    when every step lies inside the interval.
    """
    tree = BrownianTree((0, 1), 16, 0.0, 1.0, 0.25)
    for draw in (tree.step_increments, tree.flight_increments):
        with raises(ValueError, match="batch exceeds allocation capacity"):
            draw(2.0**-32, 0, 2**32 - 1)
        assert len(draw(0.25, 0, 1)) == 16


@mark.parametrize("t0", [10.0, 1000.0])
def test_brownian_tree_matches_the_reference_at_a_shifted_depth_boundary(t0: float):
    """
    Asserts that shifting the interval preserves the draws when the
    tolerance is one quarter of the span.
    """
    step_s = 1 / 32
    tree   = BrownianTree(split(seed(1), 1)[0], 2, t0, t0 + 0.1, 0.025)
    want   = [0.1983707, -0.13537198]

    assert_allclose(
        tree.increment(t0 + step_s, t0 + 2 * step_s),
        want,
        atol = 1e-5,
        rtol = 0
    )
    assert_allclose(tree.step_increments(step_s, 1, 1), want, atol=1e-5, rtol=0)


@mark.parametrize("end", [10.455, 10.91], ids=["midpoint", "endpoint"])
def test_brownian_tree_matches_the_reference_at_exact_subdivisions(end: float):
    """
    Asserts that an exact subdivision uses the value at the node even when
    multiplying by the rounded reciprocal falls short of it.
    """
    tree = BrownianTree(split(seed(1), 1)[0], 2, 10.0, 10.91, 0.025)
    want = [0.5042965, -0.7597406] if end == 10.455 else [0.9040973, -0.9012692]

    assert_allclose(tree.increment(10.0, end), want, atol=1e-5, rtol=0)
    assert_allclose(tree.step_increments(end - 10.0, 0, 1), want, atol=1e-5, rtol=0)


def test_brownian_tree_steps_from_its_own_t0():
    """
    Asserts that `BrownianTree.step_increments` counts its steps from the
    tree's `t0`, giving the increments `increment` gives over the same
    intervals of a tree that starts after zero.
    """
    tree = BrownianTree((0, 1), 2, 10.0, 11.0, 0.25)

    assert tree.step_increments(0.25, 0, 2) == [
        *tree.increment(10.0, 10.25),
        *tree.increment(10.25, 10.5)
    ]


@mark.parametrize("step", range(4))
def test_brownian_tree_matches_the_reference_on_float32_quarter_steps(step: int):
    """
    Asserts that a step rounded to float32, four of which span the float32
    path exactly, matches the reference increment at each quarter.
    """
    step_s = float(float32(0.2275))
    tree   = BrownianTree(split(seed(1), 1)[0], 2, 10.0, 10.91, 0.025)
    want   = [
        [0.2146942, -0.1179617],
        [0.28960228, -0.6417789],
        [0.4467801, -0.039356407],
        [-0.046979237, -0.10217219]
    ][step]

    assert_allclose(tree.step_increments(step_s, step, 1), want, atol=1e-5, rtol=0)


def test_brownian_tree_steps_share_exact_subdivisions():
    """
    Asserts that consecutive steps use the same value on either side of each
    quarter of the interval.
    """
    tree = BrownianTree((0, 1), 2, 10.0, 10.91, 0.025)
    want = [
        value
        for start, end in pairwise([10.0, 10.2275, 10.455, 10.6825, 10.91])
        for value in tree.increment(start, end)
    ]

    assert tree.step_increments(0.2275, 0, 4) == want
    assert tree.step_increments(0.2275, 2, 2) == want[4:]


@mark.parametrize("size", [0, 2])
def test_brownian_tree_refuses_a_wrapping_step_index(size: int):
    """
    Asserts that the last valid step index cannot wrap to zero.
    """
    tree = BrownianTree((0, 1), size, 0.0, 1.0, 0.25)
    last = 2**32 - 1

    assert tree.step_increments(2.0**-32, last, 0) == []
    assert len(tree.step_increments(2.0**-32, last, 1)) == size
    with raises(ValueError, match="step index"):
        tree.step_increments(2.0**-32, last, 2)
