//! Carries each drone's velocity toward its command under the speed and
//! acceleration bounds of `thermur.environment.plant.Plant`.

use crate::vector::{V3, norm};

/// The lag and the bounds of the autopilot.
#[derive(Clone, Copy)]
pub struct Plant {
    pub climb_m_s: f32,
    pub climbing_m_s2: f32,
    pub descending_m_s2: f32,
    pub descent_m_s: f32,
    pub lag_s: f32,
    pub level_m_s: f32,
    pub level_m_s2: f32,
}

impl Plant {
    /// Holds a command within the speed bounds.
    pub fn held(&self, command: V3) -> V3 {
        capped(self.climb_m_s, self.level_m_s, -self.descent_m_s, command)
    }

    /// Computes the acceleration carrying `velocity` toward `command`.
    pub fn tracked(&self, command: V3, velocity: V3) -> V3 {
        let held = self.held(command);
        capped(
            self.climbing_m_s2,
            self.level_m_s2,
            -self.descending_m_s2,
            std::array::from_fn(|axis| (held[axis] - velocity[axis]) / self.lag_s),
        )
    }
}

/// Shortens the horizontal part of `vector` to at most `level` and clips
/// its vertical part between `low` and `high`.
pub fn capped(high: f32, level: f32, low: f32, vector: V3) -> V3 {
    let length = norm([vector[0], vector[1], 0.0]);
    let shrink = 1.0_f32.min(level / length.max(f32::MIN_POSITIVE));
    [
        vector[0] * shrink,
        vector[1] * shrink,
        vector[2].clamp(low, high),
    ]
}
