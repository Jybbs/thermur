//! The compiled core of Thermur's flight, and its Python binding.

mod air;
mod bindings;
mod brownian;
mod flight;
mod key;
mod launch;
mod plant;
mod radio;
mod slots;
mod statistics;
mod vector;

/// The module Python imports as `thermur_core`.
#[pyo3::pymodule]
mod thermur_core {
    #[pymodule_export]
    use crate::bindings::{Flights, autocorrelation_s, sky_visibility};

    use pyo3::exceptions::PyValueError;
    use pyo3::{PyResult, pyclass, pyfunction, pymethods};

    use crate::brownian::BrownianTree as InnerTree;
    use crate::key;
    use crate::launch::{self, LaunchSpec};

    /// Cached-descent virtual Brownian tree for one leaf of a flight's path.
    #[pyclass(name = "BrownianTree")]
    struct PyBrownianTree {
        inner: InnerTree,
    }

    #[pymethods]
    impl PyBrownianTree {
        /// Builds a tree over `[t0, t1]` at resolution `tol` for `size` floats,
        /// raising `ValueError` unless `t0` is below `t1`, the span and its
        /// reciprocal fit in float32, and `tol` is at least 2^-31 of the span.
        #[new]
        fn new(leaf_key: [u32; 2], size: usize, t0: f64, t1: f64, tol: f64) -> PyResult<Self> {
            InnerTree::new(leaf_key, size, t0, t1, tol)
                .map(|inner| Self { inner })
                .map_err(PyValueError::new_err)
        }

        /// Returns the increment over `[start, end]`, raising `ValueError`
        /// where either time lies outside `[t0, t1]`.
        fn increment(&mut self, start: f64, end: f64) -> PyResult<Vec<f32>> {
            self.inner
                .increment(start, end)
                .map_err(PyValueError::new_err)
        }

        /// Returns `count` consecutive increments of `step_s` each as a flat
        /// list, step `first` starting `first` steps after `t0` and each step
        /// matching `increment` over the same absolute times, raising
        /// `ValueError` where a step leaves `[t0, t1]` or its index exceeds `u32::MAX`.
        fn step_increments(&mut self, step_s: f64, first: u32, count: u32) -> PyResult<Vec<f32>> {
            self.inner
                .step_increments(step_s, first, count)
                .map_err(PyValueError::new_err)
        }

        /// Returns `count` consecutive increments of `step_s` each as a flat
        /// list, in the float32 arithmetic the compiled flight steps its
        /// times by from zero, raising `ValueError` where `t0` is not zero,
        /// a step leaves `[t0, t1]`, or its index exceeds `u32::MAX`.
        fn flight_increments(&mut self, step_s: f64, first: u32, count: u32) -> PyResult<Vec<f32>> {
            self.inner
                .flight_increments(step_s, first, count)
                .map_err(PyValueError::new_err)
        }
    }

    /// Hashes `counter` under `key` with Threefry-2x32.
    #[pyfunction]
    fn threefry(key: [u32; 2], counter: [u32; 2]) -> [u32; 2] {
        key::threefry(key, counter)
    }

    /// Builds a Threefry key from the low 32 bits of a signed 64-bit seed.
    #[pyfunction]
    fn seed(value: i64) -> [u32; 2] {
        key::seed(value)
    }

    /// Folds `data` into `key`.
    #[pyfunction]
    fn fold_in(key: [u32; 2], data: u32) -> [u32; 2] {
        key::fold_in(key, data)
    }

    /// Splits `key` into `count` subkeys.
    #[pyfunction]
    fn split(key: [u32; 2], count: u32) -> Vec<[u32; 2]> {
        key::split(key, count)
    }

    /// Derives `(launch, path, radio, noise)` subkeys for one flight.
    #[pyfunction]
    fn flight_keys(key: [u32; 2]) -> [[u32; 2]; 4] {
        key::flight_keys(key)
    }

    /// Draws `count` uniform `f32` values on `[0, 1)`.
    #[pyfunction]
    fn uniforms(key: [u32; 2], count: u32) -> Vec<f32> {
        key::uniforms(key, count)
    }

    /// Draws `count` standard normal `f32` values.
    #[pyfunction]
    fn normals(key: [u32; 2], count: u32) -> Vec<f32> {
        key::normals(key, count)
    }

    /// Draws one packet-loss uniform per sender at `step`, where `senders`
    /// holds one row of equal width per receiver in row-major order, raising
    /// `ValueError` where it does not divide into such rows.
    #[pyfunction]
    fn packet_draws(
        radio_key: [u32; 2],
        step: u32,
        receivers: Vec<i32>,
        senders: Vec<i32>,
    ) -> PyResult<Vec<f32>> {
        key::packet_draws(radio_key, step, receivers, senders).ok_or_else(|| {
            PyValueError::new_err("senders must hold one row of equal width per receiver")
        })
    }

    /// Draws per-drone zig uniforms for `drones` at `step`.
    #[pyfunction]
    fn zig_draws(noise_key: [u32; 2], step: u32, drones: u32) -> Vec<f32> {
        key::zig_draws(noise_key, step, drones)
    }

    /// Draws `(positions, velocities)` for a flock launch, where `center_m`
    /// holds `(x, y, height)` and `heading` holds `(course_deg, scatter_deg,
    /// cruise_m_s)`.
    #[pyfunction]
    fn launch_flock(
        launch_key: [u32; 2],
        drones: u32,
        axes: [f32; 3],
        center_m: [f32; 3],
        spacing_m: f32,
        reach_m: f32,
        heading: [f32; 3],
    ) -> PyResult<(Vec<f32>, Vec<f32>)> {
        launch::validate_count(drones as usize).map_err(PyValueError::new_err)?;
        Ok(launch::launch(
            launch_key,
            LaunchSpec {
                axes,
                center_m,
                course_deg: heading[0],
                cruise_m_s: heading[2],
                drones,
                reach_m,
                scatter_deg: heading[1],
                spacing_m,
            },
        ))
    }
}

#[cfg(test)]
mod parity_tests {
    use crate::brownian::BrownianTree;
    use crate::key::{flight_keys, normals, seed, split};
    use crate::launch::{LaunchSpec, launch};

    /// Lists the round constants of SHA-256.
    fn round_constants() -> [u32; 64] {
        [
            0x428a_2f98,
            0x7137_4491,
            0xb5c0_fbcf,
            0xe9b5_dba5,
            0x3956_c25b,
            0x59f1_11f1,
            0x923f_82a4,
            0xab1c_5ed5,
            0xd807_aa98,
            0x1283_5b01,
            0x2431_85be,
            0x550c_7dc3,
            0x72be_5d74,
            0x80de_b1fe,
            0x9bdc_06a7,
            0xc19b_f174,
            0xe49b_69c1,
            0xefbe_4786,
            0x0fc1_9dc6,
            0x240c_a1cc,
            0x2de9_2c6f,
            0x4a74_84aa,
            0x5cb0_a9dc,
            0x76f9_88da,
            0x983e_5152,
            0xa831_c66d,
            0xb003_27c8,
            0xbf59_7fc7,
            0xc6e0_0bf3,
            0xd5a7_9147,
            0x06ca_6351,
            0x1429_2967,
            0x27b7_0a85,
            0x2e1b_2138,
            0x4d2c_6dfc,
            0x5338_0d13,
            0x650a_7354,
            0x766a_0abb,
            0x81c2_c92e,
            0x9272_2c85,
            0xa2bf_e8a1,
            0xa81a_664b,
            0xc24b_8b70,
            0xc76c_51a3,
            0xd192_e819,
            0xd699_0624,
            0xf40e_3585,
            0x106a_a070,
            0x19a4_c116,
            0x1e37_6c08,
            0x2748_774c,
            0x34b0_bcb5,
            0x391c_0cb3,
            0x4ed8_aa4a,
            0x5b9c_ca4f,
            0x682e_6ff3,
            0x748f_82ee,
            0x78a5_636f,
            0x84c8_7814,
            0x8cc7_0208,
            0x90be_fffa,
            0xa450_6ceb,
            0xbef9_a3f7,
            0xc671_78f2,
        ]
    }

    /// Folds one 64-byte block into the SHA-256 `state`.
    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut schedule = [0_u32; 64];
        for (slot, word) in schedule.iter_mut().zip(block.as_chunks::<4>().0) {
            *slot = u32::from_be_bytes(*word);
        }
        for idx in 16..64 {
            let early = schedule[idx - 15];
            let late = schedule[idx - 2];
            let mixed_early = early.rotate_right(7) ^ early.rotate_right(18) ^ (early >> 3);
            let mixed_late = late.rotate_right(17) ^ late.rotate_right(19) ^ (late >> 10);
            schedule[idx] = schedule[idx - 16]
                .wrapping_add(mixed_early)
                .wrapping_add(schedule[idx - 7])
                .wrapping_add(mixed_late);
        }
        let mut work = *state;
        for (constant, &word) in round_constants().into_iter().zip(&schedule) {
            let (head, tail) = (work[0], work[4]);
            let tail_sum = tail.rotate_right(6) ^ tail.rotate_right(11) ^ tail.rotate_right(25);
            let choice = (tail & work[5]) ^ (!tail & work[6]);
            let first = work[7]
                .wrapping_add(tail_sum)
                .wrapping_add(choice)
                .wrapping_add(constant)
                .wrapping_add(word);
            let head_sum = head.rotate_right(2) ^ head.rotate_right(13) ^ head.rotate_right(22);
            let majority = (head & work[1]) ^ (head & work[2]) ^ (work[1] & work[2]);
            work.rotate_right(1);
            work[4] = work[4].wrapping_add(first);
            work[0] = first.wrapping_add(head_sum.wrapping_add(majority));
        }
        for (slot, delta) in state.iter_mut().zip(work) {
            *slot = slot.wrapping_add(delta);
        }
    }

    /// Hashes the little-endian bytes of `floats` with SHA-256, keeping the
    /// first eight bytes of the digest.
    fn sha256_prefix(floats: &[f32]) -> u64 {
        let mut msg = Vec::with_capacity(floats.len() * 4 + 72);
        for &val in floats {
            msg.extend_from_slice(&val.to_le_bytes());
        }
        let bit_len = (msg.len() as u64) * 8;
        msg.push(0x80);
        while (msg.len() % 64) != 56 {
            msg.push(0);
        }
        msg.extend_from_slice(&bit_len.to_be_bytes());

        let mut state: [u32; 8] = [
            0x6a09_e667,
            0xbb67_ae85,
            0x3c6e_f372,
            0xa54f_f53a,
            0x510e_527f,
            0x9b05_688c,
            0x1f83_d9ab,
            0x5be0_cd19,
        ];
        for block in msg.as_chunks::<64>().0 {
            compress(&mut state, block);
        }
        (u64::from(state[0]) << 32) | u64::from(state[1])
    }

    #[test]
    fn normals_10_seeds_10000_match_jax_x86_64_sha256() {
        let expected: [u64; 10] = [
            0x7855_a4df_74b0_bbc0,
            0xc29f_170b_db1c_66ab,
            0x5cd8_186c_badb_e235,
            0xf861_968e_b3d2_c4c1,
            0x57df_3011_e235_523c,
            0xba69_d8b4_92f1_26ca,
            0x560a_328d_2dc2_676d,
            0x53d5_d17d_76bd_c196,
            0x8521_d306_e2b8_32ca,
            0x6247_a98c_a1d5_5362,
        ];
        for (idx, want) in (0_i64..).zip(expected) {
            let got = sha256_prefix(&normals(seed(idx), 10_000));
            assert_eq!(
                got, want,
                "normal seed {idx}: got {got:016x}, want {want:016x}"
            );
        }
    }

    /// Pins the crate's own launch draws, which `tests/py/core` holds to
    /// `jax` within the rounding a `jax` normal varies by with its shape.
    #[test]
    fn launch_10_seeds_keep_their_sha256() {
        let seeds = split(seed(0), 10);
        let default_want: [(u64, u64); 10] = [
            (0x8db9_6887_2801_227a, 0x0956_3fe0_7363_ba20),
            (0x7742_4e79_5727_6458, 0xfa40_c9b8_a947_e52b),
            (0x351b_450b_3d6f_3c83, 0x4d71_dab1_5687_7d65),
            (0xa60a_d4a7_e453_76d7, 0x7734_9a69_ed0f_a1e4),
            (0x9cdc_64a0_85c9_2e55, 0x347a_eff4_50fa_c0d4),
            (0x3341_8652_9a67_c84e, 0xbeb3_a69f_cd38_1c1d),
            (0x4d7e_808a_5e4a_7acf, 0x3f15_de90_19b4_b8eb),
            (0x587a_2588_51ec_a6e4, 0x47ae_3866_eb48_6bd9),
            (0xf5d4_5b37_2ebe_372e, 0x7aed_7c1f_1006_3abd),
            (0x5752_a297_8721_94fd, 0x3f9e_0584_dbcc_76e4),
        ];
        for (idx, &(want_pos, want_vel)) in default_want.iter().enumerate() {
            let (pos, vel) = launch(
                flight_keys(seeds[idx])[0],
                LaunchSpec {
                    axes: [5.6, 2.8, 1.0],
                    center_m: [1000.0, 1000.0, 150.0],
                    course_deg: 180.0,
                    cruise_m_s: 10.0,
                    drones: 100,
                    reach_m: 960.0,
                    scatter_deg: 10.0,
                    spacing_m: 15.0,
                },
            );
            assert_eq!(sha256_prefix(&pos), want_pos, "default pos seed {idx}");
            assert_eq!(sha256_prefix(&vel), want_vel, "default vel seed {idx}");
        }

        let clamped_want: [(u64, u64); 10] = [
            (0x8c87_edf2_1a48_c389, 0xb6a7_b0d7_4f13_f9fe),
            (0x1bfb_72b1_ef1c_7e57, 0x5b55_3bd1_f1d6_5ae4),
            (0x1b85_5b27_2ac3_99b4, 0x14e1_12c4_2e24_eccd),
            (0x020e_7b8e_b067_35bc, 0xac42_b4aa_cd53_8e68),
            (0x9caa_5b2d_9f4d_64c0, 0xafde_139b_3c47_f16a),
            (0xa180_2f9e_7686_1dba, 0xce95_a2cf_34ed_3d4b),
            (0xa882_5143_fb80_598d, 0x21af_fcf7_decf_3916),
            (0xf498_fc7c_5075_0320, 0xa638_e07a_944a_2789),
            (0x8ee4_b944_f580_d17d, 0x41c1_34ae_227d_07b2),
            (0x96bd_e520_859c_5270, 0x3460_0f23_1c12_a5ea),
        ];
        for (idx, &(want_pos, want_vel)) in clamped_want.iter().enumerate() {
            let (pos, vel) = launch(
                flight_keys(seeds[idx])[0],
                LaunchSpec {
                    axes: [5.6, 2.8, 1.0],
                    center_m: [1000.0, 1000.0, 1.0],
                    course_deg: 180.0,
                    cruise_m_s: 10.0,
                    drones: 100,
                    reach_m: 5.0,
                    scatter_deg: 10.0,
                    spacing_m: 15.0,
                },
            );
            assert_eq!(sha256_prefix(&pos), want_pos, "clamped pos seed {idx}");
            assert_eq!(sha256_prefix(&vel), want_vel, "clamped vel seed {idx}");
        }
    }

    /// Pins the crate's own Brownian increments, which `tests/py/core` holds
    /// to `diffrax` within the rounding a `jax` normal varies by with its shape.
    #[test]
    fn brownian_10_seeds_6000_steps_keep_their_sha256() {
        let seeds = split(seed(0), 10);
        let expected: [(u64, u32, u32, u32); 10] = [
            (0x7cc9_5a6c_cf6a_9abb, 0x3e53_bae2, 0xbe09_f476, 0x3e37_ed52),
            (0x7513_55cc_a346_c09b, 0xbd90_1889, 0x3e8a_663e, 0x3df4_0ce7),
            (0xf782_6e49_35cf_40d1, 0x3d9c_8fa1, 0xbd89_7722, 0xbe34_197b),
            (0x5871_8181_b17b_2bea, 0x3e04_aa42, 0x3db3_f5c3, 0xbd6b_5dd2),
            (0xc6bb_8ae1_fa0c_a573, 0x3cd3_c821, 0x3d27_7b61, 0xbdd1_95e5),
            (0x6a57_ab9b_6064_c278, 0x3d0c_9af0, 0xbd4c_2a16, 0x3e27_f4e5),
            (0x140c_35b1_086f_0f77, 0x3e05_1a19, 0x3ce4_2dc4, 0xbd9b_e092),
            (0x5fcb_6faa_9a46_dab7, 0x3e56_aa45, 0x3cf2_2f93, 0x3e04_f4c7),
            (0x3065_726e_e64f_8883, 0xbdd7_7ad6, 0x3d08_0384, 0x3e54_28ee),
            (0x562c_3c33_5d31_2e4b, 0x3d1c_a10a, 0xbe08_1f61, 0x3e38_f99f),
        ];
        for (idx, &(want_sha, w0, w1, w5999)) in expected.iter().enumerate() {
            let leaf_key = split(flight_keys(seeds[idx])[1], 5)[0];
            let mut tree = BrownianTree::new(leaf_key, 24, 0.0, 120.02, 0.005)
                .expect("the default flight's tree is valid");
            let out = tree
                .flight_increments(0.02, 0, 6000)
                .expect("6,000 steps stay inside the tree");
            assert_eq!(out[0].to_bits(), w0, "brownian seed {idx} step 0");
            assert_eq!(out[24].to_bits(), w1, "brownian seed {idx} step 1");
            assert_eq!(
                out[5999 * 24].to_bits(),
                w5999,
                "brownian seed {idx} step 5999"
            );
            assert_eq!(sha256_prefix(&out), want_sha, "brownian seed {idx} sha256");
        }
    }
}
