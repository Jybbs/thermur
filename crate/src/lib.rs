//! The compiled core of Thermur's flight, and its Python binding.

mod brownian;
mod key;
mod launch;

/// The module Python imports as `thermur_core`.
#[pyo3::pymodule]
mod thermur_core {
    use pyo3::{pyclass, pyfunction, pymethods};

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
        /// Builds a tree over `[t0, t1]` at resolution `tol` for `size` floats.
        #[new]
        fn new(leaf_key: [u32; 2], size: usize, t0: f32, t1: f32, tol: f32) -> Self {
            Self {
                inner: InnerTree::new(leaf_key, size, t0, t1, tol),
            }
        }

        /// Returns the increment over `[start, end]`.
        fn increment(&mut self, start: f32, end: f32) -> Vec<f32> {
            self.inner.increment(start, end)
        }

        /// Returns `count` consecutive increments from step `first` as a flat list.
        fn step_increments(&mut self, step_s: f32, first: u32, count: u32) -> Vec<f32> {
            self.inner.step_increments(step_s, first, count)
        }
    }

    /// Hashes `counter` under `key` with Threefry-2x32.
    #[pyfunction]
    fn threefry(key: [u32; 2], counter: [u32; 2]) -> [u32; 2] {
        key::threefry(key, counter)
    }

    /// Builds a Threefry key from an integer seed.
    #[pyfunction]
    fn seed(value: u64) -> [u32; 2] {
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

    /// Draws packet-loss uniforms for `receivers` and `senders` at `step`.
    #[pyfunction]
    fn packet_draws(
        radio_key: [u32; 2],
        step: u32,
        receivers: Vec<i32>,
        senders: Vec<i32>,
    ) -> Vec<f32> {
        key::packet_draws(radio_key, step, receivers, senders)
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
    ) -> (Vec<f32>, Vec<f32>) {
        launch::launch(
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
        )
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
        for (idx, want) in expected.iter().enumerate() {
            let got = sha256_prefix(&normals(seed(idx as u64), 10_000));
            assert_eq!(
                got, *want,
                "normal seed {idx}: got {got:016x}, want {want:016x}"
            );
        }
    }

    #[test]
    fn launch_10_seeds_match_jax_x86_64_sha256() {
        let seeds = split(seed(0), 10);
        let default_want: [(u64, u64); 10] = [
            (0x89d8_bb24_161d_309f, 0x675b_2f4f_e11b_e1ec),
            (0x7742_4e79_5727_6458, 0xf5db_1806_cfbb_6340),
            (0x351b_450b_3d6f_3c83, 0xe6aa_843e_a068_02e8),
            (0xa60a_d4a7_e453_76d7, 0xf4a4_6c79_5072_c9c7),
            (0x27d5_cf9f_6417_ed81, 0x0379_c9ae_4dcc_e780),
            (0x3341_8652_9a67_c84e, 0x99d3_0b52_01a4_0444),
            (0x323d_8cdc_f1aa_bb71, 0xd87d_1718_b1df_7d75),
            (0xa05a_33d2_eb04_3180, 0x1786_5efb_6d5d_07dc),
            (0xf5d4_5b37_2ebe_372e, 0x4d12_9155_be68_97db),
            (0xe119_874f_5049_d4f2, 0x2e4a_a524_4765_446f),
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
            (0x8c87_edf2_1a48_c389, 0xab92_f9a8_5ad7_3cc4),
            (0x1bfb_72b1_ef1c_7e57, 0x064f_42a3_954b_f83c),
            (0x1b85_5b27_2ac3_99b4, 0x8bd2_cd82_f510_ad41),
            (0x020e_7b8e_b067_35bc, 0xf238_6597_9bbd_22e2),
            (0x9caa_5b2d_9f4d_64c0, 0x3aeb_fcae_a3b9_e095),
            (0xa180_2f9e_7686_1dba, 0x5167_f19d_ed51_5069),
            (0xa882_5143_fb80_598d, 0x1ebe_c9a4_1680_a02f),
            (0xf498_fc7c_5075_0320, 0x389d_932a_f3b3_f0d0),
            (0x8ee4_b944_f580_d17d, 0x4965_31c2_dc8f_0ac1),
            (0x96bd_e520_859c_5270, 0xec4a_903a_5f6d_4287),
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

    #[test]
    fn brownian_10_seeds_6000_steps_match_jax_x86_64_sha256() {
        let seeds = split(seed(0), 10);
        let expected: [(u64, u32, u32, u32); 10] = [
            (0xae0f_1d8f_70db_c98c, 0x3e53_bae2, 0xbe09_f476, 0x3e37_ed52),
            (0xc657_5138_c67d_38a7, 0xbd90_1889, 0x3e8a_663e, 0x3df4_0ce7),
            (0x45ce_d05c_eab7_2f95, 0x3d9c_8fa1, 0xbd89_7722, 0xbe34_197b),
            (0x3d2f_7fa4_ebfe_c228, 0x3e04_aa42, 0x3db3_f5c3, 0xbd6b_5dd2),
            (0x6206_66d6_0d32_0423, 0x3cd3_c821, 0x3d27_7b61, 0xbdd1_95e5),
            (0x285e_f388_689e_309f, 0x3d0c_9af0, 0xbd4c_2a16, 0x3e27_f4e5),
            (0x9f63_46ab_b393_1db1, 0x3e05_1a19, 0x3ce4_2dc4, 0xbd9b_e092),
            (0xdae8_9bc9_cbfa_2929, 0x3e56_aa45, 0x3cf2_2f93, 0x3e04_f4c7),
            (0xa7b9_f0c7_ca9b_2ce2, 0xbdd7_7ad6, 0x3d08_0384, 0x3e54_28ee),
            (0x1377_b5b1_3baf_1cd0, 0x3d1c_a10a, 0xbe08_1f61, 0x3e38_f99f),
        ];
        for (idx, &(want_sha, w0, w1, w5999)) in expected.iter().enumerate() {
            let leaf_key = split(flight_keys(seeds[idx])[1], 5)[0];
            let mut tree = BrownianTree::new(leaf_key, 24, 0.0, 120.02, 0.005);
            let out = tree.step_increments(0.02, 0, 6000);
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
