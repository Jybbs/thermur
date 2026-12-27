//! Draws the numbers `jax.random` draws from a threefry2x32 key under JAX's
//! partitionable threefry stream, its default since JAX 0.5, so one seed
//! yields the same launch, increments, losses, and zigs as the `jax` code.

/// A threefry2x32 key, the two words `jax.random.key_data` prints.
pub type Key = [u32; 2];

const PARITY: u32 = 0x1BD1_1BDA;
const ROTATIONS: [[u32; 4]; 2] = [[13, 15, 26, 6], [17, 29, 16, 24]];

/// Hashes the counter `(high, low)` under `key` through the 20 rounds of
/// Threefry-2x32, as `jax._src.random.threefry2x32` lowers it.
pub fn threefry(key: Key, high: u32, low: u32) -> [u32; 2] {
    let schedule = [key[0], key[1], key[0] ^ key[1] ^ PARITY];
    let mut words = [high.wrapping_add(schedule[0]), low.wrapping_add(schedule[1])];
    for block in 0..5 {
        for rotation in ROTATIONS[block % 2] {
            words[0] = words[0].wrapping_add(words[1]);
            words[1] = words[1].rotate_left(rotation) ^ words[0];
        }
        words[0] = words[0].wrapping_add(schedule[(block + 1) % 3]);
        words[1] = words[1]
            .wrapping_add(schedule[(block + 2) % 3])
            .wrapping_add(block as u32 + 1);
    }
    words
}

/// Builds the key `jax.random.key(seed)` builds for a 32-bit seed, its
/// high word zero and its low word the seed's two's complement.
pub fn seeded(seed: i32) -> Key {
    [0, seed as u32]
}

/// Derives the `index`th of the keys `jax.random.split` derives, which
/// hashes the 64-bit counter `index` and so matches `fold_in` at `index`.
pub fn split(key: Key, index: u32) -> Key {
    threefry(key, 0, index)
}

/// Folds `data` into `key` as `jax.random.fold_in` does, `data` taken as
/// the unsigned word an `int32` casts to.
pub fn fold_in(key: Key, data: u32) -> Key {
    threefry(key, 0, data)
}

/// Draws the `index`th 32 random bits of an array from `key`, counting in
/// row-major order.
pub fn bits(key: Key, index: u64) -> u32 {
    let words = threefry(key, (index >> 32) as u32, index as u32);
    words[0] ^ words[1]
}

/// Draws the `index`th number of `jax.random.uniform(key, shape)`, the
/// mantissa of a float in `[1, 2)` filled from the bits less one.
pub fn uniform(key: Key, index: u64) -> f32 {
    (f32::from_bits(bits(key, index) >> 9 | 0x3F80_0000) - 1.0).max(0.0)
}

/// Draws the `index`th number of `jax.random.normal(key, shape)`, the
/// inverse error function of a uniform draw on `(-1, 1)` times the square
/// root of two.
pub fn normal(key: Key, index: u64) -> f32 {
    let low = (-1.0_f32).next_up();
    let floats = f32::from_bits(bits(key, index) >> 9 | 0x3F80_0000) - 1.0;
    let drawn = (floats * (1.0 - low) + low).max(low);
    std::f32::consts::SQRT_2 * inverse_erf(drawn)
}

/// Computes the inverse error function in single precision by the
/// polynomials of Giles (2010), the ones XLA's `ErfInv` lowers `f32` to.
pub fn inverse_erf(x: f32) -> f32 {
    const CENTRAL: [f32; 9] = [
        2.810_226_4e-8,
        3.432_739_4e-7,
        -3.523_387_7e-6,
        -4.391_506_5e-6,
        2.185_808_7e-4,
        -1.253_725e-3,
        -4.177_681_6e-3,
        2.466_407_3e-1,
        1.501_409_4,
    ];
    const TAIL: [f32; 9] = [
        -2.002_142_6e-4,
        1.009_505_6e-4,
        1.349_343_2e-3,
        -3.673_428_4e-3,
        5.739_507_7e-3,
        -7.622_461_3e-3,
        9.438_870_5e-3,
        1.001_674_1,
        2.832_976_8,
    ];
    if x.abs() == 1.0 {
        return x * f32::MAX;
    }
    let w = -(-x * x).ln_1p();
    let (coefficients, w) = if w < 5.0 {
        (CENTRAL, w - 2.5)
    } else {
        (TAIL, w.sqrt() - 3.0)
    };
    coefficients[1..]
        .iter()
        .fold(coefficients[0], |sum, &coefficient| coefficient + sum * w)
        * x
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_match_jax() {
        let key = seeded(7);
        assert_eq!(key, [0, 7]);
        let split_keys: Vec<Key> = (0..4).map(|index| split(key, index)).collect();
        assert_eq!(
            split_keys,
            vec![
                [3_625_411_723, 1_954_958_720],
                [195_045_567, 4_062_205_631],
                [966_301_609, 1_948_237_315],
                [276_534_068, 1_641_862_660],
            ]
        );
        assert_eq!(seeded(-3), [0, 4_294_967_293]);
    }

    #[test]
    fn draws_match_jax() {
        let key = seeded(7);
        let uniforms: Vec<f32> = (0..5).map(|index| uniform(key, index)).collect();
        assert_eq!(
            uniforms,
            [0.674_089_9, 0.974_616_9, 0.302_843_57, 0.443_958_52, 0.730_886_6]
        );
        let normals: Vec<f32> = (0..5).map(|index| normal(key, index)).collect();
        let expected = [0.451_235_15, 1.953_450_9, -0.516_239_46, -0.140_940_29, 0.615_496_7];
        for (drawn, wanted) in normals.iter().zip(expected) {
            assert!((drawn - wanted).abs() <= 2.0 * f32::EPSILON * wanted.abs().max(1.0));
        }
    }
}
