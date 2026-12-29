//! Reads the channels of the air at each drone's position, interpolating
//! linearly between the points of one uniform `(time, height, y, x)` grid
//! and holding the edge's value past it, as `map_coordinates` with
//! `order=1` and `mode="nearest"` reads them.

use crate::vector::V3;
use num_traits::ToPrimitive;

/// The channels on one uniform grid, as `thermur.environment.air.Air`
/// lays them out.
pub struct Air {
    /// Every channel's value, `(channel, time, height, row, column)` in
    /// row-major order.
    pub channels: Vec<f32>,
    /// The name of each channel.
    pub names: Vec<String>,
    /// The grid's first point along each axis.
    pub origin: [f32; 4],
    /// The points along each axis.
    pub shape: [usize; 4],
    /// The distance between neighboring points along each axis.
    pub spacing: [f32; 4],
}

impl Air {
    /// Rejects invalid divisors once, before sampling any grid point.
    pub fn validate_spacing(spacing: [f32; 4]) -> Result<(), &'static str> {
        if spacing.iter().all(|step| step.is_finite() && *step > 0.0) {
            Ok(())
        } else {
            Err("Air spacing must be finite and positive on every axis")
        }
    }

    /// Finds the place of the channel called `name`.
    pub fn channel(&self, name: &str) -> Option<usize> {
        self.names.iter().position(|held| held == name)
    }

    /// Reads every channel at `position` at the time `t`.
    pub fn sampled(&self, position: V3, t: f32) -> Vec<f32> {
        let coordinates = [
            (t - 0.0) / self.spacing[0],
            (position[2] - self.origin[1]) / self.spacing[1],
            (position[1] - self.origin[2]) / self.spacing[2],
            (position[0] - self.origin[3]) / self.spacing[3],
        ];
        let nodes: Vec<[(usize, f32); 2]> = coordinates
            .iter()
            .zip(self.shape)
            .map(|(&coordinate, size)| {
                let lower = coordinate.floor();
                let upper = coordinate - lower;
                let fixed = |at: f32| at.max(0.0).to_usize().unwrap_or(usize::MAX).min(size - 1);
                [(fixed(lower), 1.0 - upper), (fixed(lower + 1.0), upper)]
            })
            .collect();
        let per = self.shape.iter().product::<usize>();
        let mut readings = vec![0.0; self.names.len()];
        for corner in 0..16 {
            let picks: [(usize, f32); 4] =
                std::array::from_fn(|axis| nodes[axis][corner >> (3 - axis) & 1]);
            let weight = picks[1..]
                .iter()
                .fold(picks[0].1, |product, pick| product * pick.1);
            let flat = ((picks[0].0 * self.shape[1] + picks[1].0) * self.shape[2] + picks[2].0)
                * self.shape[3]
                + picks[3].0;
            for (channel, reading) in readings.iter_mut().enumerate() {
                *reading += weight * self.channels[channel * per + flat];
            }
        }
        readings
    }
}

#[cfg(test)]
mod tests {
    use super::Air;

    #[test]
    fn spacing_must_be_positive_and_finite_on_each_axis() {
        assert!(Air::validate_spacing([0.1, 1.0, 2.0, 3.0]).is_ok());
        for axis in 0..4 {
            for bad in [0.0, -1.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
                let mut spacing = [1.0; 4];
                spacing[axis] = bad;
                assert!(Air::validate_spacing(spacing).is_err());
            }
        }
    }
}
