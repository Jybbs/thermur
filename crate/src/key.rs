//! The Threefry-2x32 counter-based generator of Salmon et al., "Parallel
//! random numbers: as easy as 1, 2, 3", <https://doi.org/10.1145/2063384.2063405>,
//! at the 20 rounds JAX's default keys run, together with the key derivations
//! and uniform and normal draws `thermur` reads from it.

use std::f32::consts::SQRT_2;

pub(crate) type Key = [u32; 2];

const PARITY: u32 = 0x1BD1_1BDA;
const ROTATIONS: [u32; 8] = [13, 15, 26, 6, 17, 29, 16, 24];

/// Hashes `counter` under `key` with Threefry-2x32.
#[must_use]
pub(crate) fn threefry(key: [u32; 2], counter: [u32; 2]) -> [u32; 2] {
    let schedule = [key[0], key[1], key[0] ^ key[1] ^ PARITY];
    let mut low = counter[0].wrapping_add(schedule[0]);
    let mut high = counter[1].wrapping_add(schedule[1]);

    let quads = ROTATIONS.as_chunks::<4>().0.iter().cycle();
    for (injection, rotations) in (1..=5_u32).zip(quads) {
        for &rotation in rotations {
            low = low.wrapping_add(high);
            high = high.rotate_left(rotation) ^ low;
        }
        let at = injection as usize;
        low = low.wrapping_add(schedule[at % 3]);
        high = high
            .wrapping_add(schedule[(at + 1) % 3])
            .wrapping_add(injection);
    }
    [low, high]
}

/// Builds a key from an integer seed, matching `jax.random.key` at JAX's
/// default 32-bit integers, which keep only the low 32 bits of the seed.
#[must_use]
pub(crate) const fn seed(value: i64) -> [u32; 2] {
    [0, (value.cast_unsigned() & 0xFFFF_FFFF) as u32]
}

/// Folds `data` into `key`, matching `jax.random.fold_in`.
#[must_use]
pub(crate) fn fold_in(key: [u32; 2], data: u32) -> [u32; 2] {
    threefry(key, [0, data])
}

/// Splits `key` into `N` subkeys, matching partitionable `jax.random.split`.
#[must_use]
pub(crate) fn split_array<const N: usize>(key: [u32; 2]) -> [[u32; 2]; N] {
    let mut out = [[0_u32; 2]; N];
    for (index, slot) in out.iter_mut().enumerate() {
        *slot = fold_in(key, u32::try_from(index).expect("split fits in u32"));
    }
    out
}

/// Splits `key` into `count` subkeys, matching partitionable `jax.random.split`.
#[must_use]
pub(crate) fn split(key: [u32; 2], count: u32) -> Vec<[u32; 2]> {
    (0..count).map(|index| fold_in(key, index)).collect()
}

/// Derives the `(launch, path, radio, noise)` subkeys of one flight.
#[must_use]
pub(crate) fn flight_keys(key: [u32; 2]) -> [[u32; 2]; 4] {
    split_array::<4>(key)
}

/// Draws element `index` of `jax.random.uniform(key, ..., dtype=float32)` on `[0, 1)`.
#[must_use]
pub(crate) fn uniform_at(key: [u32; 2], index: u32) -> f32 {
    let [a, b] = threefry(key, [0, index]);
    let bits = ((a ^ b) >> 9) | 0x3F80_0000;
    f32::from_bits(bits) - 1.0_f32
}

/// Draws `count` uniform `f32` values on `[0, 1)` under `key`.
#[must_use]
pub(crate) fn uniforms(key: [u32; 2], count: u32) -> Vec<f32> {
    (0..count).map(|index| uniform_at(key, index)).collect()
}

/// Evaluates XLA CPU's single-precision `log1p(x)` for `x > -1.0`.
#[must_use]
fn xla_log1p(x: f32) -> f32 {
    if x.abs() < f32::from_bits(0x3ED4_13CD) {
        let mut q = 1.0_f32;
        for bits in [
            0x4171_01AD_u32,
            0x42A6_185B,
            0x435D_C32D,
            0x439A_8CA3,
            0x4358_6D8A,
            0x4270_7982,
        ] {
            q = q.mul_add(x, f32::from_bits(bits));
        }
        let mut p = f32::from_bits(0x383D_E04B);
        for bits in [
            0x3EFF_40C5_u32,
            0x40D2_84FA,
            0x41EF_4B9C,
            0x4273_CC76,
            0x4264_73AD,
            0x41A0_5101,
        ] {
            p = p.mul_add(x, f32::from_bits(bits));
        }
        let x2 = x * x;
        let x3 = x2 * x;
        let tail = (-0.5_f32).mul_add(x2, (p / q) * x3);
        return x + tail;
    }

    let shifted = (1.0_f32 + x).max(f32::MIN_POSITIVE);
    let bits = shifted.to_bits();
    let exp_raw = i16::try_from(bits >> 23).expect("exponent fits in i16");
    let mut exp = f32::from(exp_raw - 127) + 1.0_f32;
    let mantissa = f32::from_bits(0x3F00_0000 | (bits & 0x807F_FFFF));
    let small = mantissa < f32::from_bits(0x3F35_04F3);
    let reduced = if small {
        exp -= 1.0_f32;
        (mantissa - 1.0_f32) + mantissa
    } else {
        mantissa - 1.0_f32
    };
    let sq = reduced * reduced;
    let cube = reduced * sq;

    let p0 = f32::from_bits(0x3D90_21BB)
        .mul_add(reduced, f32::from_bits(0xBDEB_D1B8))
        .mul_add(reduced, f32::from_bits(0x3DEF_251A));
    let p1 = f32::from_bits(0xBDFE_5D4F)
        .mul_add(reduced, f32::from_bits(0x3E11_E9BF))
        .mul_add(reduced, f32::from_bits(0xBE2A_AE50));
    let p2 = f32::from_bits(0x3E4C_CEAC)
        .mul_add(reduced, f32::from_bits(0xBE7F_FFFC))
        .mul_add(reduced, f32::from_bits(0x3EAA_AAAA));

    let poly = p0.mul_add(cube, p1).mul_add(cube, p2);
    let lo = poly.mul_add(cube, exp * f32::from_bits(0xB95E_8083));
    let quad = sq.mul_add(-0.5_f32, reduced);
    exp.mul_add(f32::from_bits(0x3F31_8000), lo + quad)
}

/// Evaluates XLA's single-precision inverse error function (`lax.erf_inv`).
#[must_use]
pub(crate) fn erf_inv(x: f32) -> f32 {
    if x.abs().to_bits() == 1.0_f32.to_bits() {
        return x * f32::INFINITY;
    }
    let w = -xla_log1p((-x) * x);
    let p = if w < 5.0_f32 {
        let y = w - 2.5_f32;
        let mut acc = f32::from_bits(0x32F1_6588);
        for bits in [
            0x34B8_4B36_u32,
            0xB66C_7357,
            0xB693_5AC1,
            0x3965_32DB,
            0xBAA4_5408,
            0xBB88_E4EF,
            0x3E7C_8F63,
            0x3FC0_2E2F,
        ] {
            acc = acc.mul_add(y, f32::from_bits(bits));
        }
        acc
    } else {
        let y = w.sqrt() - 3.0_f32;
        let mut acc = f32::from_bits(0xB951_F09B);
        for bits in [
            0x38D3_B56B_u32,
            0x3AB0_DC72,
            0xBB70_BDE7,
            0x3BBC_127B,
            0xBBF9_C5D7,
            0x3C1A_A57E,
            0x3F80_36DB,
            0x4035_4F7E,
        ] {
            acc = acc.mul_add(y, f32::from_bits(bits));
        }
        acc
    };
    p * x
}

/// Draws element `index` of `jax.random.normal(key, ..., dtype=float32)`.
#[must_use]
pub(crate) fn normal_at(key: [u32; 2], index: u32) -> f32 {
    let low = f32::from_bits((-1.0_f32).to_bits() - 1);
    let width = 1.0_f32 - low;
    let unit = uniform_at(key, index);
    let u = (unit * width + low).max(low);
    SQRT_2 * erf_inv(u)
}

/// Fills `out` with standard normal `f32` values drawn under `key`.
pub(crate) fn fill_normals(key: [u32; 2], out: &mut [f32]) {
    for (index, slot) in out.iter_mut().enumerate() {
        let counter = u32::try_from(index).expect("draw length fits in u32");
        *slot = normal_at(key, counter);
    }
}

/// Draws `count` standard normal `f32` values under `key`.
#[must_use]
pub(crate) fn normals(key: [u32; 2], count: u32) -> Vec<f32> {
    let mut out = vec![0.0_f32; count as usize];
    fill_normals(key, &mut out);
    out
}

/// Draws one packet-loss uniform value per sender, matching `Radio.draws`
/// broadcasting a column of `receivers` against the rows of `senders`, which
/// holds one row of equal width per receiver in row-major order.
///
/// Returns `None` where `senders` does not divide into one such row per
/// receiver.
#[must_use]
pub(crate) fn packet_draws(
    radio_key: [u32; 2],
    step: u32,
    receivers: impl IntoIterator<Item = i32, IntoIter: ExactSizeIterator>,
    senders: impl IntoIterator<Item = i32, IntoIter: ExactSizeIterator>,
) -> Option<Vec<f32>> {
    let (receivers, mut senders) = (receivers.into_iter(), senders.into_iter());
    let spare = senders
        .len()
        .checked_rem(receivers.len())
        .unwrap_or(senders.len());
    if spare != 0 {
        return None;
    }
    let width = senders.len().checked_div(receivers.len()).unwrap_or(0);
    let stepped = fold_in(radio_key, step);
    let mut draws = Vec::with_capacity(senders.len());
    for receiver in receivers {
        let heard = fold_in(stepped, receiver.cast_unsigned());
        draws.extend(
            senders
                .by_ref()
                .take(width)
                .map(|sender| uniform_at(fold_in(heard, sender.cast_unsigned()), 0)),
        );
    }
    Some(draws)
}

/// Draws per-drone zig uniforms matching `Composite.excited`.
#[must_use]
pub(crate) fn zig_draws(noise_key: [u32; 2], step: u32, drones: u32) -> Vec<f32> {
    uniforms(fold_in(noise_key, step), drones)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xla_log1p_matches_jax_cpu_bits() {
        let cases = [
            (-0.447_552_83_f32, 0xBF17_E8E5_u32),
            (-0.143_611_55_f32, 0xBE1E_C080),
            (-0.243_575_f32, 0xBE8E_ED00),
            (-0.260_081_56_f32, 0xBE9A_38E5),
            (-0.659_125_8_f32, 0xBF89_C24A),
            (-0.666_987_06_f32, 0xBF8C_BED6),
            (-0.137_357_12_f32, 0xBE17_4CF3),
            (-0.110_738_76_f32, 0xBDF0_5CA8),
        ];
        for (x, want) in cases {
            let got = xla_log1p(x).to_bits();
            assert_eq!(got, want, "x={x}: got {got:#010x}, want {want:#010x}");
        }
    }

    #[test]
    fn seed_keeps_the_low_32_bits_of_signed_and_wide_values() {
        let cases = [
            (-1_i64, 0xFFFF_FFFF_u32),
            (i64::from(i32::MIN), 0x8000_0000),
            (1_i64 << 32, 0),
            ((1_i64 << 32) + 5, 5),
            (i64::MAX, 0xFFFF_FFFF),
            (i64::MIN, 0),
        ];
        for (value, low) in cases {
            assert_eq!(seed(value), [0, low], "seed {value}");
        }
    }

    #[test]
    fn packet_draws_pair_each_receiver_with_its_row_of_senders() {
        let key = seed(1);
        let pair = |receiver: i32, sender: i32| {
            let stepped = fold_in(key, 1);
            let heard = fold_in(stepped, receiver.cast_unsigned());
            uniform_at(fold_in(heard, sender.cast_unsigned()), 0)
        };
        assert_eq!(
            packet_draws(key, 1, [0], [1, 2]),
            Some(vec![pair(0, 1), pair(0, 2)])
        );
        assert_eq!(
            packet_draws(key, 1, [0, 3], [1, 2, -1, 4]),
            Some(vec![pair(0, 1), pair(0, 2), pair(3, -1), pair(3, 4)])
        );
        let none = [0_i32; 0];
        assert_eq!(packet_draws(key, 1, none, none), Some(Vec::new()));
        assert_eq!(packet_draws(key, 1, [0, 3], none), Some(Vec::new()));
        assert_eq!(packet_draws(key, 1, [0, 3], [1, 2, 4]), None);
        assert_eq!(packet_draws(key, 1, none, [1]), None);
    }

    #[test]
    fn normal_matches_jax_cpu_bits() {
        let key = seed(0);
        let expected = [0x3FCF_B2BD_u32, 0x4001_9DF0, 0xBEDE_0017, 0xBDA1_0222];
        for (i, want) in expected.iter().enumerate() {
            let got = normal_at(key, u32::try_from(i).expect("index fits")).to_bits();
            assert_eq!(got, *want, "index {i}: got {got:#010x}, want {want:#010x}");
        }
    }
}
