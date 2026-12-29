"""
Pins the Threefry-2x32 key derivations and uniform, normal, packet-loss, and
zig draws from ten seeds.
"""

from hashlib import sha256
from numpy   import array, array_equal, asarray, float32, int32
from pytest  import mark, param, raises

from thermur.controller.schemas import Radio
from thermur_core               import (
    flight_keys, fold_in, normals, packet_draws, seed, split, threefry,
    uniforms, zig_draws
)


@mark.parametrize("value", range(10))
def test_key_derivations_use_successive_counters(value: int):
    """
    Asserts that the launch, path, radio, and noise keys use counters zero
    through three within each seed.
    """
    root = seed(value)
    assert root == [0, value]
    keys = split(root, 10)
    assert keys == [threefry(root, [0, index]) for index in range(10)]
    assert flight_keys(keys[value]) == [threefry(
        keys[value],
        [0, index]
    ) for index in range(4)]


@mark.parametrize(
    "value",
    [
        param(-1, id="negative"),
        param(-2**31, id="int32-floor"),
        param(2**32, id="bit-32"),
        param(2**32 + 5, id="above-32-bits"),
        param(2**63 - 1, id="int64-ceiling"),
        param(-2**63, id="int64-floor")
    ]
)
def test_seed_keeps_the_low_word_of_a_signed_or_wide_value(value: int):
    """
    Asserts that negative and wide seeds retain their low 32 bits.
    """
    assert seed(value) == [0, value & 0xFFFFFFFF]


@mark.parametrize(
    ("receivers", "senders"),
    [
        param([0], [[1, 2]], id="one-receiver"),
        param([0, 3, 7], [[1, 2], [-1, 4], [0, 98]], id="receiver-column")
    ]
)
def test_packet_draws_broadcast_a_receiver_column_as_the_flight_does(
    receivers : list[int],
    senders   : list[list[int]]
):
    """
    Asserts that `packet_draws` gives every sender in a receiver's row
    the draw `Radio.draws` gives it, broadcasting the column of receivers
    against the rows of senders as `Radio.heard` passes them.
    """
    table = array(senders, dtype=int32)

    assert array_equal(
        asarray(
            packet_draws(
                flight_keys(seed(1))[2],
                1,
                receivers,
                table.ravel().tolist()
            ),
            dtype = float32
        ).reshape(table.shape),
        asarray(
            Radio().draws(
                flight_keys(seed(1))[2],
                array(receivers, dtype=int32)[:, None],
                table,
                int32(1)
            )
        )
    )


@mark.parametrize(
    ("receivers", "senders"),
    [
        param([0, 3], [1, 2, 4], id="ragged-rows"),
        param([], [1], id="no-receiver")
    ]
)
def test_packet_draws_refuse_senders_that_fill_no_whole_row(
    receivers : list[int],
    senders   : list[int]
):
    """
    Asserts that `packet_draws` raises where `senders` holds no whole row
    per receiver, dropping no sender.
    """
    with raises(ValueError, match="one row of equal width per receiver"):
        packet_draws((0, 1), 1, receivers, senders)


def test_packet_and_zig_draws_follow_their_key_paths_bit_for_bit():
    """
    Checks the step, receiver, and sender counters separately from the
    per-drone zig draws, including negative sender indices.
    """
    receivers = [0, 0, 1, 1, 7, 99]
    senders   = [-1, 3, -1, 42, 0, 98]
    for value in range(10):
        _, _, radio, noise = flight_keys(seed(value))
        for step in (0, 1, 10, 599, 5999):
            stepped  = fold_in(radio, step)
            expected = [
                uniforms(fold_in(fold_in(stepped, row), sender & 0xFFFFFFFF), 1)[0]
                for row, sender in zip(receivers, senders, strict=True)
            ]
            assert packet_draws(radio, step, receivers, senders) == expected
            assert zig_draws(noise, step, 1000) == uniforms(fold_in(noise, step), 1000)


@mark.parametrize(
    ("data", "key"),
    [
        param(0, (0, 0), id="zeros"),
        param(7, (0x243F6A88, 0x85A308D3), id="mixed"),
        param(0xFFFFFFFF, (0xFFFFFFFF, 0xFFFFFFFF), id="ones")
    ]
)
def test_threefry_hashes_a_counter_as_fold_in_does(data: int, key: tuple[int, int]):
    """
    Asserts that hashing the counter `(0, data)` under a key's two words
    gives the words of the key `fold_in` derives from them and `data`.
    """
    assert threefry(key, (0, data)) == fold_in(key, data)


def test_uniform_and_normal_draws_keep_their_bits():
    """
    Pins 10,000 float32 draws per seed, covering both branches of `erf_inv`.
    """
    expected = [
        ("09e869a8be16f25a", "7855a4df74b0bbc0"),
        ("db591aeec5fdc0a5", "c29f170bdb1c66ab"),
        ("1aa08f7e63dd7805", "5cd8186cbadbe235"),
        ("9ca0d63ef59a130b", "f861968eb3d2c4c1"),
        ("9d45ff2496fffba9", "57df3011e235523c"),
        ("85472bb7406b7d5d", "ba69d8b492f126ca"),
        ("ff0f43b3129bd1f7", "560a328d2dc2676d"),
        ("89d6ae36305d3610", "53d5d17d76bdc196"),
        ("169e1bdb87685c11", "8521d306e2b832ca"),
        ("6cae75da8b0d1047", "6247a98ca1d55362")
    ]
    for index, pair in enumerate(expected):
        for draw, digest in zip((uniforms, normals), pair, strict=True):
            values = asarray(draw(seed(index), 10_000), dtype="<f4")
            assert sha256(values.tobytes()).hexdigest()[:16] == digest
