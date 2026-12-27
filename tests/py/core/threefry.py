"""
Pins the Threefry-2x32 key derivations and uniform, normal, packet-loss, and
zig draws `thermur_core` computes against JAX.
"""

from jax.numpy  import array, float32, int32, uint32
from jax.random import (
    fold_in as jax_fold_in, key as jax_key, key_data, normal as jax_normal,
    split as jax_split, uniform as jax_uniform, wrap_key_data
)
from numpy  import array_equal, asarray, float32 as np_f32
from pytest import mark, param

from thermur.controller.schemas import Radio
from thermur_core               import (
    flight_keys, fold_in, normals, packet_draws, seed, split, threefry,
    uniforms, zig_draws
)


@mark.parametrize("value", range(10))
def test_key_derivations_match_jax_across_seeds(value: int):
    """
    Asserts that `seed`, `split`, and `flight_keys` derive the exact words
    JAX derives for each of 10 seeds.
    """
    expected_root = jax_key(value)
    got_root      = seed(value)
    assert got_root == key_data(expected_root).tolist()

    expected_split = jax_split(expected_root, 10)
    assert split(got_root, 10) == key_data(expected_split).tolist()

    expected_flight = jax_split(expected_split[value], 4)
    assert flight_keys(split(got_root, 10)[value]) == key_data(expected_flight).tolist()


def test_packet_and_zig_draws_match_present_flight_bit_for_bit():
    """
    Asserts that `packet_draws` matches `Radio.draws` (including `-1` sender
    indices) and `zig_draws` matches `Composite.excited` across 10 seeds and
    multiple steps.
    """
    radio     = Radio()
    receivers = [0, 0, 1, 1, 7, 99]
    senders   = [-1, 3, -1, 42, 0, 98]
    r_jax     = array(receivers, dtype=int32)
    s_jax     = array(senders, dtype=int32)

    for value in range(10):
        _, _, radio_jax, noise_jax = jax_split(jax_key(value), 4)
        _, _, radio_rs, noise_rs   = flight_keys(seed(value))

        for step in (0, 1, 10, 599, 5999):
            assert array_equal(
                asarray(packet_draws(radio_rs, step, receivers, senders), dtype=np_f32),
                asarray(radio.draws(radio_jax, r_jax, s_jax, int32(step)))
            )
            assert array_equal(
                asarray(zig_draws(noise_rs, step, 1000), dtype=np_f32),
                asarray(
                    jax_uniform(
                        jax_fold_in(noise_jax, int32(step)),
                        (1000,),
                        dtype = float32
                    )
                )
            )


@mark.parametrize(
    ("data", "key"),
    [
        param(0, (0, 0), id="zeros"),
        param(7, (0x243F6A88, 0x85A308D3), id="mixed"),
        param(0xFFFFFFFF, (0xFFFFFFFF, 0xFFFFFFFF), id="ones")
    ]
)
def test_threefry_hashes_a_counter_as_jax_folds_one_in(
    data : int,
    key  : tuple[int, int]
):
    """
    Asserts that hashing the counter `(0, data)` under a key's two words
    gives the words of the key JAX's `fold_in` derives from them and `data`.
    """
    folded = jax_fold_in(wrap_key_data(array(key, uint32)), uint32(data))

    assert threefry(key, (0, data)) == key_data(folded).tolist()
    assert fold_in(key, data) == key_data(folded).tolist()


@mark.parametrize("value", range(10))
def test_uniform_and_normal_draws_match_jax_bit_for_bit(value: int):
    """
    Asserts that `uniforms` and `normals` match JAX bit for bit over 10,000
    draws per seed, covering both branches of `erf_inv`.
    """
    jax_k = jax_key(value)
    rs_k  = seed(value)

    assert array_equal(
        asarray(uniforms(rs_k, 10_000), dtype=np_f32),
        asarray(jax_uniform(jax_k, (10_000,), dtype=float32))
    )
    got_n  = asarray(normals(rs_k, 10_000), dtype=np_f32)
    want_n = asarray(jax_normal(jax_k, (10_000,), dtype=float32))
    bad    = (got_n != want_n).nonzero()[0]
    assert bad.size == 0, (
        f"seed {value}: {bad.size}/10000 differ; first idx={bad[0]} "
        f"got={int(got_n[bad[0]].view('uint32')):#010x} "
        f"want={int(want_n[bad[0]].view('uint32')):#010x}"
    )
