//! Launch positions and velocities drawn from a flight's launch key,
//! matching `Plan.launched` in `thermur.metrics.schemas`.

use std::f32::consts::PI;

use crate::key::{normal_at, split_array};

/// Each drone draws three coordinates from a stream indexed by a u32.
pub(crate) const MAX_DRONES: u32 = u32::MAX / 3;

pub(crate) fn validate_count(drones: usize) -> Result<(), &'static str> {
    if drones > MAX_DRONES as usize {
        Err("Too many drones for three launch coordinates per drone")
    } else {
        Ok(())
    }
}

/// Parameters of a flock launch, mirroring `Plan`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LaunchSpec {
    pub(crate) axes: [f32; 3],
    pub(crate) center_m: [f32; 3],
    pub(crate) course_deg: f32,
    pub(crate) cruise_m_s: f32,
    pub(crate) drones: u32,
    pub(crate) reach_m: f32,
    pub(crate) scatter_deg: f32,
    pub(crate) spacing_m: f32,
}

fn horizontal(degrees: f32) -> [f32; 3] {
    let angle = degrees * (PI / 180.0_f32);
    [angle.cos(), angle.sin(), 0.0_f32]
}

fn exact_f32(value: u32) -> f32 {
    let hi = u16::try_from(value >> 16).expect("high 16 bits fit in u16");
    let lo = u16::try_from(value & 0xFFFF).expect("low 16 bits fit in u16");
    f32::from(hi) * 65_536.0_f32 + f32::from(lo)
}

/// Draws `(positions, velocities)` as flat `3 * drones` `f32` vectors,
/// rounding as XLA's CPU backend does for `Plan.launched`, with each product
/// and sum rounded once, the two norms fused, and each division by a
/// heading's length taken as a product with its reciprocal.
#[must_use]
pub(crate) fn launch(launch_key: [u32; 2], spec: LaunchSpec) -> (Vec<f32>, Vec<f32>) {
    let [where_key, heading_key] = split_array::<2>(launch_key);
    let axes_cbrt = (spec.axes[0] * spec.axes[1] * spec.axes[2]).cbrt();
    let lengths = [
        spec.axes[0] / axes_cbrt,
        spec.axes[1] / axes_cbrt,
        spec.axes[2] / axes_cbrt,
    ];
    let volume_f32 = exact_f32(spec.drones) * 3.0_f32 / (4.0_f32 * PI);
    let scale = spec.spacing_m * volume_f32.cbrt();
    let course = horizontal(spec.course_deg);
    let cross_axis = horizontal(spec.course_deg + 90.0_f32);
    let scatter_rad = spec.scatter_deg * (PI / 180.0_f32);

    let count = spec.drones as usize;
    let mut positions = Vec::with_capacity(count * 3);
    let mut velocities = Vec::with_capacity(count * 3);

    for drone in 0..spec.drones {
        let base = drone * 3;
        let s0 = (normal_at(where_key, base) * lengths[0]) * scale;
        let s1 = (normal_at(where_key, base + 1) * lengths[1]) * scale;
        let s2 = (normal_at(where_key, base + 2) * lengths[2]) * scale;

        let east_offset = s1.mul_add(cross_axis[0], s0 * course[0]);
        let north_offset = s1.mul_add(cross_axis[1], s0 * course[1]);
        let up_offset = s2;

        let reach = east_offset
            .mul_add(east_offset, north_offset * north_offset)
            .sqrt();
        let factor = (spec.reach_m / reach.max(f32::MIN_POSITIVE)).min(1.0_f32);
        let clipped = [east_offset * factor, north_offset * factor];
        let px = spec.center_m[0] + clipped[0];
        let py = spec.center_m[1] + clipped[1];
        let altitude = spec.center_m[2] + up_offset;

        let scatter = [
            normal_at(heading_key, base) * scatter_rad,
            normal_at(heading_key, base + 1) * scatter_rad,
            normal_at(heading_key, base + 2) * scatter_rad,
        ];
        let hx = course[0] + scatter[0];
        let hy = course[1] + scatter[1];
        let hz = course[2] + scatter[2];
        let h_norm = hz
            .mul_add(hz, hx.mul_add(hx, hy * hy))
            .sqrt()
            .max(f32::MIN_POSITIVE);

        let inverse = 1.0_f32 / h_norm;
        let vx = spec.cruise_m_s * (hx * inverse);
        let vy = spec.cruise_m_s * (hy * inverse);
        let climb = spec.cruise_m_s * (hz * inverse);
        let vz = if altitude < 0.0_f32 {
            climb.abs()
        } else {
            climb
        };

        positions.extend_from_slice(&[px, py, altitude.max(0.0_f32)]);
        velocities.extend_from_slice(&[vx, vy, vz]);
    }

    (positions, velocities)
}

#[cfg(test)]
mod tests {
    use super::validate_count;

    #[test]
    fn launch_coordinates_fit_the_draw_counter() {
        let limit = (u32::MAX / 3) as usize;
        assert!(validate_count(limit).is_ok());
        assert!(validate_count(limit + 1).is_err());
    }
}
