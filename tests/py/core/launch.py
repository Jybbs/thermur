"""
Pins launch positions and velocities across ten seeds for the default flock
and a launch clamped by both the ground and the horizontal reach.
"""

from hashlib       import sha256
from numpy         import asarray
from numpy.testing import assert_array_equal
from pytest        import mark

from thermur.metrics.schemas import Plan
from thermur_core            import flight_keys, seed, split


@mark.parametrize(
    ("overrides", "expected"),
    [
        (
            {},
            [
                ("8db968872801227a", "09563fe07363ba20"),
                ("77424e7957276458", "fa40c9b8a947e52b"),
                ("351b450b3d6f3c83", "4d71dab156877d65"),
                ("a60ad4a7e45376d7", "77349a69ed0fa1e4"),
                ("9cdc64a085c92e55", "347aeff450fac0d4"),
                ("334186529a67c84e", "beb3a69fcd381c1d"),
                ("4d7e808a5e4a7acf", "3f15de9019b4b8eb"),
                ("587a258851eca6e4", "47ae3866eb486bd9"),
                ("f5d45b372ebe372e", "7aed7c1f10063abd"),
                ("5752a297872194fd", "3f9e0584dbcc76e4")
            ]
        ),
        (
            {"clearance_sd": 0.01, "reach_m": 5.0, "center_m": (1000.0, 1000.0, 1.0)},
            [
                ("8c87edf21a48c389", "b6a7b0d74f13f9fe"),
                ("1bfb72b1ef1c7e57", "5b553bd1f1d65ae4"),
                ("1b855b272ac399b4", "14e112c42e24eccd"),
                ("020e7b8eb06735bc", "ac42b4aacd538e68"),
                ("9caa5b2d9f4d64c0", "afde139b3c47f16a"),
                ("a1802f9e76861dba", "ce95a2cf34ed3d4b"),
                ("a8825143fb80598d", "21affcf7decf3916"),
                ("f498fc7c50750320", "a638e07a944a2789"),
                ("8ee4b944f580d17d", "41c134ae227d07b2"),
                ("96bde520859c5270", "34600f231c12a5ea")
            ]
        )
    ],
    ids = ["default", "ground-and-reach-clamped"]
)
def test_launch_preserves_each_seed(overrides: dict, expected: list[tuple[str, str]]):
    """
    Asserts that each plan launches the pinned cloud at its commanded
    velocity, with no initial force or spin.
    """
    plan = Plan(drones=100, **overrides)
    for key, pair in zip(split(seed(plan.seed), 10), expected, strict=True):
        flock = plan.launched(flight_keys(key)[0])
        for values, digest in zip(
            (flock.positions, flock.velocities),
            pair,
            strict = True
        ):
            assert values.shape == (plan.drones, 3)
            assert sha256(
                asarray(values, dtype="<f4").tobytes()
            ).hexdigest()[:16] == digest
        assert_array_equal(flock.commands, flock.velocities)
        assert_array_equal(flock.forces, 0)
        assert_array_equal(flock.spins, 0)
