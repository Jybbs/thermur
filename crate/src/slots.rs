//! Fills each slot of the controller with the component the settings name,
//! reading one drone's `Observation` as `thermur.controller.components`
//! does, so every candidate of every slot flies here as it flies there.

use crate::plant::Plant;
use crate::vector::{
    V3, ZERO, across, add, along, cross, divide, dot, norm, scale, sub, torque, unit,
};
use num_traits::AsPrimitive;

/// What one drone senses at one step, as `Observation` holds it.
#[derive(Clone, Default)]
pub struct Observation {
    pub centrality: f32,
    pub cruise: f32,
    pub delayed: Vec<V3>,
    pub distances: Vec<f32>,
    pub excess: f32,
    pub force: V3,
    pub forces: Vec<V3>,
    pub heard_distances: Vec<f32>,
    pub heard_offsets: Vec<V3>,
    pub neighbors: Vec<V3>,
    pub offsets: Vec<V3>,
    pub position: V3,
    pub spin: V3,
    pub spins: Vec<V3>,
    pub velocity: V3,
    pub weights: Vec<f32>,
    pub wind: V3,
}

impl Observation {
    /// Computes the cosine of each neighbor's bearing off the velocity.
    pub fn ahead(&self) -> Vec<f32> {
        let heading = unit(self.velocity);
        self.bearings()
            .iter()
            .map(|&bearing| dot(bearing, heading))
            .collect()
    }

    /// Divides each offset by its distance.
    pub fn bearings(&self) -> Vec<V3> {
        self.offsets
            .iter()
            .zip(&self.distances)
            .map(|(&offset, &distance)| divide(offset, distance.max(f32::MIN_POSITIVE)))
            .collect()
    }

    /// Divides each held sender's offset by its distance.
    pub fn heard_bearings(&self) -> Vec<V3> {
        self.heard_offsets
            .iter()
            .zip(&self.heard_distances)
            .map(|(&offset, &distance)| divide(offset, distance.max(f32::MIN_POSITIVE)))
            .collect()
    }

    /// Sums `values` weighted by `weights`.
    fn weighted(weights: impl Iterator<Item = f32>, values: impl Iterator<Item = V3>) -> V3 {
        weights
            .zip(values)
            .fold(ZERO, |sum, (weight, value)| add(sum, scale(value, weight)))
    }

    /// Lays out each neighbor's velocity less the drone's own.
    fn differences(&self, of: &[V3]) -> Vec<V3> {
        of.iter()
            .map(|&neighbor| sub(neighbor, self.velocity))
            .collect()
    }
}

/// The sky directions a projection reads and each one's six nearest.
#[derive(Clone)]
pub struct Sky {
    pub neighbors: Vec<[usize; 6]>,
    pub rays: Vec<V3>,
}

impl Sky {
    /// Evaluates the optical depth along each ray from senders at
    /// `bearings` and `distances`, as `optical_depth` does.
    pub fn depths(
        &self,
        bearings: &[V3],
        distances: &[f32],
        opacity: f32,
        radius: f32,
    ) -> Vec<f32> {
        let caps: Vec<f32> = distances
            .iter()
            .map(|&distance| {
                let hyp = distance.hypot(radius);
                (radius * radius / (hyp * (hyp + distance))).max(1e-12)
            })
            .collect();
        self.rays
            .iter()
            .map(|&ray| {
                opacity
                    * bearings
                        .iter()
                        .zip(distances)
                        .zip(&caps)
                        .map(|((&bearing, &distance), &cap)| {
                            if distance > 0.0 {
                                (-(1.0 - dot(bearing, ray)).max(0.0) / cap).exp()
                            } else {
                                0.0
                            }
                        })
                        .sum::<f32>()
            })
            .collect()
    }
}

/// A slot adding an acceleration, the cohesion, the contact, and the roost.
#[derive(Clone)]
pub enum Force {
    Centered {
        blind_deg: f32,
        sphere_m: f32,
        weight_m_s2: f32,
    },
    Centroid {
        stiffness_per_s2: f32,
    },
    Elastic {
        rest_m: f32,
        stiffness_per_s2: f32,
    },
    Fitted {
        bearing: f32,
        range_m: f32,
        rest_m: f32,
        stiffness_per_s2: f32,
    },
    HardSphere {
        sphere_m: f32,
        spread_m: f32,
        weight_m_s2: f32,
    },
    Home(Home),
    Projection(Projection),
}

/// The roost term, its fields as `Home` names them.
#[derive(Clone)]
pub struct Home {
    pub band_m: f32,
    pub bound_m_s2: f32,
    pub center_m: [f32; 2],
    pub free_share: f32,
    pub height_m: f32,
    pub orbit: f32,
    pub radius_m: f32,
    pub stiffness_per_s2: f32,
}

/// The optical-depth projection cohesion, its fields as `Projection`
/// names them.
#[derive(Clone)]
pub struct Projection {
    pub edge_m_s2: f32,
    pub homeostasis_m_s2: f32,
    pub opacity_scale: f32,
    pub radius_m: f32,
    pub sky: Sky,
    pub target_visibility: f32,
}

impl Force {
    /// Computes the slot's acceleration on one drone.
    pub fn call(&self, observation: &Observation) -> V3 {
        match self {
            Self::Centered {
                blind_deg,
                sphere_m,
                weight_m_s2,
            } => {
                let ahead = observation.ahead();
                let limit = -(blind_deg / 2.0).to_radians().cos();
                let mut counted = 0u32;
                let mut sum = ZERO;
                for ((&distance, &cosine), bearing) in observation
                    .distances
                    .iter()
                    .zip(&ahead)
                    .zip(observation.bearings())
                {
                    if distance > 0.0 && cosine > limit {
                        counted += 1;
                        if distance > *sphere_m {
                            sum = add(sum, bearing);
                        }
                    }
                }
                divide(
                    scale(sum, observation.centrality * weight_m_s2),
                    counted.max(1).as_(),
                )
            }
            Self::Centroid { stiffness_per_s2 } => {
                let count: f32 = observation.offsets.len().as_();
                let sum = observation
                    .offsets
                    .iter()
                    .fold(ZERO, |sum, &offset| add(sum, offset));
                scale(divide(sum, count), *stiffness_per_s2)
            }
            Self::Elastic {
                rest_m,
                stiffness_per_s2,
            } => Observation::weighted(
                observation
                    .distances
                    .iter()
                    .map(|distance| stiffness_per_s2 * (distance - rest_m)),
                observation.bearings().into_iter(),
            ),
            Self::Fitted {
                bearing,
                range_m,
                rest_m,
                stiffness_per_s2,
            } => {
                let ahead = observation.ahead();
                Observation::weighted(
                    observation
                        .distances
                        .iter()
                        .zip(ahead)
                        .map(|(&distance, cosine)| {
                            let share = distance / range_m;
                            stiffness_per_s2 * (distance - rest_m) / (1.0 + share * share)
                                * (1.0 + bearing * cosine)
                        }),
                    observation.bearings().into_iter(),
                )
            }
            Self::HardSphere {
                sphere_m,
                spread_m,
                weight_m_s2,
            } => {
                let heard = observation
                    .distances
                    .iter()
                    .filter(|&&distance| distance > 0.0)
                    .count();
                let pushed = Observation::weighted(
                    observation.distances.iter().map(|&distance| {
                        if distance > 0.0 {
                            let past = (distance - sphere_m).max(0.0) / spread_m;
                            (-(past * past) / 2.0).exp()
                        } else {
                            0.0
                        }
                    }),
                    observation.bearings().into_iter(),
                );
                divide(scale(pushed, -weight_m_s2), heard.max(1).as_())
            }
            Self::Home(home) => home.call(observation),
            Self::Projection(projection) => projection.call(observation),
        }
    }
}

impl Home {
    fn call(&self, observation: &Observation) -> V3 {
        let ground_3 = add(observation.velocity, observation.wind);
        let ground = [ground_3[0], ground_3[1], 0.0];
        let outward = [
            observation.position[0] - self.center_m[0],
            observation.position[1] - self.center_m[1],
            0.0,
        ];
        let radius = norm(outward);
        let speed = norm(ground);
        let turning = (self.radius_m - 2.0 * speed * speed / self.bound_m_s2).max(0.0);
        let free = self.free_share * turning;
        let span = (turning - free).max(f32::MIN_POSITIVE);
        let share = ((radius - free) / span).clamp(0.0, 1.0);
        let strength = self.bound_m_s2 * (share * share);
        let radial = unit(outward);
        let tangent = [-radial[1], radial[0], 0.0];
        let heading = unit(ground);
        let outwardness = f32::midpoint(1.0, dot(radial, heading));
        let direction = unit(add(
            scale(radial, -1.0),
            scale(tangent, self.orbit * outwardness),
        ));
        let lateral = if radius > free {
            scale(
                sub(direction, scale(heading, dot(direction, heading))),
                strength,
            )
        } else {
            ZERO
        };
        let away = observation.position[2] - self.height_m;
        let outside = away - away.clamp(-self.band_m / 2.0, self.band_m / 2.0);
        let vertical =
            -self.stiffness_per_s2 * outside - 2.0 * self.stiffness_per_s2.sqrt() * ground_3[2];
        [lateral[0], lateral[1], vertical]
    }
}

impl Projection {
    fn call(&self, observation: &Observation) -> V3 {
        let sky = &self.sky;
        let depths = sky.depths(
            &observation.heard_bearings(),
            &observation.heard_distances,
            self.opacity_scale,
            self.radius_m,
        );
        let transmittance: Vec<f32> = depths.iter().map(|depth| (-depth).exp()).collect();
        let opacity: Vec<f32> = transmittance.iter().map(|clear| 1.0 - clear).collect();
        let contrast: Vec<f32> = sky
            .neighbors
            .iter()
            .zip(&opacity)
            .map(|(around, &own)| {
                let count: f32 = around.len().as_();
                let spread = around
                    .iter()
                    .map(|&other| (own - opacity[other]) * (own - opacity[other]))
                    .sum::<f32>()
                    / count;
                ((spread + 1e-12).sqrt() - 1e-6).max(0.0)
            })
            .collect();
        let total = contrast.iter().sum::<f32>();
        let edge = divide(
            Observation::weighted(contrast.iter().copied(), sky.rays.iter().copied()),
            total.max(1e-6),
        );
        let count: f32 = transmittance.len().as_();
        let visibility = transmittance.iter().sum::<f32>() / count;
        let gradient = self.gradient(observation);
        sub(
            scale(edge, self.edge_m_s2),
            scale(
                gradient,
                self.homeostasis_m_s2 * (visibility - self.target_visibility) * self.radius_m,
            ),
        )
    }

    /// Differentiates the mean sky visibility over a shift of the drone's
    /// position at no shift, the gradient `grad(sky_from)` takes.
    fn gradient(&self, observation: &Observation) -> V3 {
        let radius = self.radius_m;
        let rays = &self.sky.rays;
        let mut gradient = ZERO;
        let senders: Vec<(V3, f32, f32, f32)> = observation
            .heard_offsets
            .iter()
            .zip(&observation.heard_distances)
            .filter(|&(_, &distance)| distance > 0.0)
            .map(|(&offset, _)| {
                let distance = norm(offset);
                let hyp = distance.hypot(radius);
                let denominator = hyp * (hyp + distance);
                let raw = radius * radius / denominator;
                let slope = if raw > 1e-12 {
                    -radius * radius * (2.0 * distance + distance * distance / hyp + hyp)
                        / (denominator * denominator)
                } else {
                    0.0
                };
                (
                    divide(offset, distance.max(f32::MIN_POSITIVE)),
                    distance,
                    raw.max(1e-12),
                    slope,
                )
            })
            .collect();
        for &ray in rays {
            let mut depth = 0.0;
            let mut change = ZERO;
            for &(bearing, distance, cap, slope) in &senders {
                let gap = 1.0 - dot(bearing, ray);
                let shortfall = gap.max(0.0);
                let term = (-shortfall / cap).exp();
                depth += term;
                let gap_change = if gap > 0.0 {
                    divide(sub(ray, scale(bearing, dot(bearing, ray))), distance)
                } else {
                    ZERO
                };
                let cap_change = scale(bearing, -slope);
                let exponent_change = add(
                    scale(gap_change, -1.0 / cap),
                    scale(cap_change, shortfall / (cap * cap)),
                );
                change = add(change, scale(exponent_change, term));
            }
            let clear = (-self.opacity_scale * depth).exp();
            gradient = add(gradient, scale(change, -self.opacity_scale * clear));
        }
        divide(gradient, rays.len().as_())
    }
}

/// The coupling slot, setting the rate at which a drone aligns with each
/// neighbor.
#[derive(Clone)]
pub enum Coupling {
    Anisotropic {
        across: f32,
        coupling_per_s: f32,
    },
    Constant {
        coupling_per_s: f32,
    },
    Metric {
        coupling_per_s: f32,
        onset_k: f32,
        range_m: f32,
    },
    Salient {
        alpha: f32,
        coupling_per_s: f32,
        lag_s: f32,
    },
    Weighted {
        coupling_per_s: f32,
        range_m: f32,
    },
}

impl Coupling {
    /// Reports whether the coupling reads the excess-temperature channel.
    pub fn reads_excess(&self) -> bool {
        matches!(self, Self::Metric { .. })
    }

    /// Computes the rate for each neighbor of one drone.
    pub fn call(&self, observation: &Observation) -> Vec<f32> {
        match self {
            Self::Anisotropic {
                across,
                coupling_per_s,
            } => observation
                .ahead()
                .into_iter()
                .map(|cosine| coupling_per_s * (1.0 + across * (1.0 - cosine * cosine)))
                .collect(),
            Self::Constant { coupling_per_s } => vec![*coupling_per_s; observation.distances.len()],
            Self::Metric {
                coupling_per_s,
                onset_k,
                range_m,
            } => observation
                .distances
                .iter()
                .map(|&distance| {
                    coupling_per_s
                        * if observation.excess >= *onset_k && distance > *range_m {
                            0.0
                        } else {
                            1.0
                        }
                })
                .collect(),
            Self::Salient {
                alpha,
                coupling_per_s,
                lag_s,
            } => {
                let saliences = salience(observation, *alpha, *lag_s);
                let total = saliences.iter().sum::<f32>();
                let count: f32 = saliences.len().as_();
                saliences
                    .iter()
                    .map(|&value| {
                        coupling_per_s
                            * count
                            * if total > 0.0 {
                                value / total.max(f32::MIN_POSITIVE)
                            } else {
                                1.0 / count
                            }
                    })
                    .collect()
            }
            Self::Weighted {
                coupling_per_s,
                range_m,
            } => observation
                .distances
                .iter()
                .map(|&distance| coupling_per_s * (-distance / range_m).exp())
                .collect(),
        }
    }
}

/// Computes each neighbor's salience, as `Salient.saliences` does.
fn salience(observation: &Observation, alpha: f32, lag_s: f32) -> Vec<f32> {
    let heading = unit(observation.velocity);
    observation
        .offsets
        .iter()
        .zip(&observation.neighbors)
        .zip(&observation.delayed)
        .map(|((&offset, &neighbor), &delayed)| {
            let mean = sub(scale(add(neighbor, delayed), 0.5), observation.velocity);
            let before = sub(offset, scale(mean, lag_s));
            let now = unit(offset);
            let then = unit(before);
            let turned = norm(cross(then, now)).atan2(dot(then, now));
            turned / lag_s
                * (f32::midpoint(1.0, dot(now, heading)) * f32::midpoint(1.0, dot(then, heading)))
                    .powf(alpha)
        })
        .collect()
}

/// The heading slot.
#[derive(Clone)]
pub enum Heading {
    Consensus {
        centering: f32,
    },
    Delayed,
    Overdamped,
    InertialSpin {
        friction: f32,
        inertia_s: f32,
    },
    Conserved {
        friction: f32,
        inertia_s: f32,
    },
    Nonmutual {
        asymmetry: f32,
        friction: f32,
        inertia_s: f32,
    },
    Quartic {
        friction: f32,
        inertia_s: f32,
        quartic: f32,
    },
}

impl Heading {
    /// Computes the pull of the neighbors on one drone.
    pub fn call(&self, observation: &Observation) -> V3 {
        let weights = observation.weights.iter().copied();
        match self {
            Self::Consensus { centering } => {
                let differences = observation.differences(&observation.neighbors);
                let count: f32 = differences.len().as_();
                let mean_weight = observation.weights.iter().sum::<f32>() / count;
                let mean = divide(
                    differences.iter().fold(ZERO, |sum, &value| add(sum, value)),
                    count,
                );
                add(
                    Observation::weighted(weights, differences.into_iter()),
                    scale(mean, centering * mean_weight),
                )
            }
            Self::Delayed => Observation::weighted(
                weights,
                observation.differences(&observation.delayed).into_iter(),
            ),
            Self::Overdamped | Self::InertialSpin { .. } | Self::Conserved { .. } => {
                Observation::weighted(
                    weights,
                    observation.differences(&observation.neighbors).into_iter(),
                )
            }
            Self::Nonmutual { asymmetry, .. } => Observation::weighted(
                weights
                    .zip(observation.ahead())
                    .map(|(weight, cosine)| weight * (1.0 + asymmetry * cosine)),
                observation.differences(&observation.neighbors).into_iter(),
            ),
            Self::Quartic { quartic, .. } => {
                let differences = observation.differences(&observation.neighbors);
                let cruise_sq = observation.cruise * observation.cruise;
                Observation::weighted(
                    weights.zip(&differences).map(|(weight, &difference)| {
                        weight * (1.0 + quartic * dot(difference, difference) / cruise_sq)
                    }),
                    differences.iter().copied(),
                )
            }
        }
    }

    fn spinning(&self) -> Option<(f32, f32)> {
        match self {
            Self::InertialSpin {
                friction,
                inertia_s,
            }
            | Self::Conserved {
                friction,
                inertia_s,
            }
            | Self::Nonmutual {
                friction,
                inertia_s,
                ..
            }
            | Self::Quartic {
                friction,
                inertia_s,
                ..
            } => Some((*friction, *inertia_s)),
            _ => None,
        }
    }

    fn damping(&self, observation: &Observation) -> V3 {
        match self {
            Self::Conserved { friction, .. } => {
                let count: f32 = observation.spins.len().as_();
                let sum = observation
                    .spins
                    .iter()
                    .fold(ZERO, |sum, &spin| add(sum, sub(observation.spin, spin)));
                scale(divide(sum, count), *friction)
            }
            _ => scale(
                observation.spin,
                self.spinning().map_or(0.0, |(friction, _)| friction),
            ),
        }
    }

    /// Adds `force` to the pull, returning the rate of the command and of
    /// the spin, as each heading's `steered` does.
    pub fn steered(&self, force: V3, observation: &Observation) -> (V3, V3) {
        let command = observation.velocity;
        if let Some((_, inertia_s)) = self.spinning() {
            let spin = observation.spin;
            let turning = torque(force, command);
            (
                cross(add(spin, turning), command),
                add(
                    divide(
                        sub(
                            torque(self.call(observation), command),
                            self.damping(observation),
                        ),
                        inertia_s,
                    ),
                    cross(turning, spin),
                ),
            )
        } else {
            let pull = self.call(observation);
            let rate = if matches!(self, Self::Consensus { .. }) {
                add(pull, across(force, command))
            } else {
                across(add(pull, force), command)
            };
            (rate, ZERO)
        }
    }

    /// Splits a Brownian increment across the command between the command
    /// and the spin.
    pub fn kicked(&self, increment: V3, observation: &Observation) -> (V3, V3) {
        match self.spinning() {
            Some((friction, inertia_s)) => (
                ZERO,
                divide(
                    scale(torque(increment, observation.velocity), friction.sqrt()),
                    inertia_s,
                ),
            ),
            None => (increment, ZERO),
        }
    }
}

/// The noise slot.
#[derive(Clone)]
pub enum Noise {
    Intrinsic {
        copying_per_s: f32,
        spontaneous: f32,
    },
    Persistent {
        persistence_s: f32,
        strength_m_s2: f32,
    },
    Vectorial {
        amplitude: f32,
        floor: f32,
    },
    White {
        amplitude: f32,
    },
    Zig(Zig),
}

/// The zig's fields, as `Zig` names them.
#[derive(Clone)]
pub struct Zig {
    pub accel_m_s2: f32,
    pub amplitude: f32,
    pub back_s: f32,
    pub branching: f32,
    pub cue_s: f32,
    pub reaction_s: f32,
    pub refractory_s: f32,
    pub side_s: f32,
}

impl Zig {
    fn zig_s(&self) -> f32 {
        self.side_s + self.back_s
    }

    fn zigging(&self, countdown: f32) -> bool {
        countdown > self.refractory_s && countdown <= self.refractory_s + self.zig_s()
    }
}

/// Turns the horizontal part of `velocity` a quarter turn to the left.
fn left(velocity: V3) -> V3 {
    unit(cross([0.0, 0.0, 1.0], velocity))
}

impl Noise {
    /// Computes the acceleration the slot's state adds.
    pub fn call(&self, observation: &Observation) -> V3 {
        match self {
            Self::Persistent { .. } => observation.force,
            Self::Zig(zig) => {
                let [countdown, side, _] = observation.force;
                let push = if zig.zigging(countdown) {
                    side * zig.accel_m_s2
                        * if zig.refractory_s + zig.back_s < countdown {
                            1.0
                        } else {
                            -1.0
                        }
                } else {
                    0.0
                };
                scale(left(observation.velocity), push)
            }
            _ => ZERO,
        }
    }

    /// Computes the amplitudes of the increments on the command and on the
    /// state.
    pub fn amplitudes(&self, observation: &Observation) -> (f32, f32) {
        match self {
            Self::Intrinsic {
                copying_per_s,
                spontaneous,
            } => {
                let differences = observation.differences(&observation.neighbors);
                let count: f32 = differences.len().as_();
                let disagreement = differences
                    .iter()
                    .map(|&value| dot(value, value))
                    .sum::<f32>()
                    / count;
                (
                    (spontaneous * spontaneous + copying_per_s * disagreement / 3.0).sqrt(),
                    0.0,
                )
            }
            Self::Persistent {
                persistence_s,
                strength_m_s2,
            } => (0.0, strength_m_s2 * (2.0 / persistence_s).sqrt()),
            Self::Vectorial { amplitude, floor } => {
                let count: f32 = observation.neighbors.len().as_();
                let mean = divide(
                    observation
                        .neighbors
                        .iter()
                        .fold(ZERO, |sum, &value| add(sum, unit(value))),
                    count,
                );
                (amplitude / norm(mean).max(*floor), 0.0)
            }
            Self::White { amplitude } => (*amplitude, 0.0),
            Self::Zig(zig) => (zig.amplitude, 0.0),
        }
    }

    /// Computes the rate of the slot's state.
    pub fn relaxation(&self, observation: &Observation) -> V3 {
        match self {
            Self::Persistent { persistence_s, .. } => {
                divide(scale(observation.force, -1.0), *persistence_s)
            }
            _ => ZERO,
        }
    }

    /// Steps the slot's state, `observation.force` holding the state the
    /// step leaves.
    pub fn excited(
        &self,
        delay_s: f32,
        draw: f32,
        observation: &Observation,
        step_s: f32,
        turn: V3,
    ) -> V3 {
        let Self::Zig(zig) = self else {
            return observation.force;
        };
        let [countdown, side, _] = observation.force;
        let start = zig.refractory_s + zig.zig_s();
        let zigging: Vec<bool> = observation
            .distances
            .iter()
            .zip(&observation.forces)
            .map(|(&distance, force)| distance > 0.0 && zig.zigging(force[0]))
            .collect();
        let neighbors: f32 = observation.distances.len().as_();
        let hazard = -(-zig.branching / neighbors).ln_1p() / zig.zig_s();
        let resting = countdown <= 0.0;
        let walled = resting && norm([turn[0], turn[1], 0.0]) >= zig.accel_m_s2;
        let count: f32 = zigging.iter().filter(|&&on| on).count().as_();
        let copied = resting && !walled && draw < -(-hazard * count * step_s).exp_m1();
        if walled {
            let side = if dot(turn, left(observation.velocity)) >= 0.0 {
                1.0
            } else {
                -1.0
            };
            [start + zig.reaction_s, side, 0.0]
        } else if copied {
            let leaning = observation
                .forces
                .iter()
                .zip(&zigging)
                .map(|(force, &on)| if on { force[1] } else { 0.0 })
                .sum::<f32>();
            [
                start + (zig.reaction_s + zig.cue_s - delay_s).max(0.0),
                if leaning >= 0.0 { 1.0 } else { -1.0 },
                0.0,
            ]
        } else {
            [(countdown - step_s).max(0.0), side, 0.0]
        }
    }
}

/// The speed slot.
#[derive(Clone)]
pub enum Speed {
    Cruise {
        cruise_m_s: f32,
        fixed: bool,
        relaxation_s: f32,
    },
    Marginal {
        amplitude: f32,
        confinement_per_s: f32,
        fixed: bool,
    },
}

impl Speed {
    /// Tells whether the slot holds each drone at the cruise speed.
    pub fn fixed(&self) -> bool {
        match self {
            Self::Cruise { fixed, .. } | Self::Marginal { fixed, .. } => *fixed,
        }
    }

    /// Computes the acceleration along the drone's command.
    pub fn call(&self, observation: &Observation) -> V3 {
        let velocity = observation.velocity;
        match self {
            Self::Cruise {
                cruise_m_s,
                relaxation_s,
                ..
            } => divide(
                scale(unit(velocity), cruise_m_s - norm(velocity)),
                *relaxation_s,
            ),
            Self::Marginal {
                confinement_per_s, ..
            } => {
                let speed = norm(velocity);
                let imitation = observation
                    .weights
                    .iter()
                    .zip(&observation.neighbors)
                    .map(|(weight, &neighbor)| weight * (norm(neighbor) - speed))
                    .sum::<f32>();
                let cruise = observation.cruise;
                let excess = dot(velocity, velocity) - cruise * cruise;
                let slope = confinement_per_s / cruise.powi(6) * 8.0 * excess.powi(3);
                sub(scale(unit(velocity), imitation), scale(velocity, slope))
            }
        }
    }

    /// Scales the part of a unit increment along the command.
    pub fn kicked(&self, increment: V3, observation: &Observation) -> V3 {
        match self {
            Self::Marginal { amplitude, .. } => {
                scale(along(increment, observation.velocity), *amplitude)
            }
            Self::Cruise { .. } => ZERO,
        }
    }
}

/// The slots summed into the rate of each drone's command.
#[derive(Clone)]
pub struct Composite {
    pub cohesion: Force,
    pub contact: Force,
    pub coupling: Coupling,
    pub heading: Heading,
    pub noise: Noise,
    pub plant: Plant,
    pub roost: Force,
    pub speed: Speed,
}

impl Composite {
    /// Sums the slots into the rate of one drone's command and of its spin,
    /// setting the observation's weights from the coupling on the way.
    pub fn rates(&self, observation: &mut Observation) -> (V3, V3) {
        let force = add(
            add(
                add(
                    self.cohesion.call(observation),
                    self.contact.call(observation),
                ),
                self.noise.call(observation),
            ),
            self.roost.call(observation),
        );
        observation.weights = self.coupling.call(observation);
        let (turned, spun) = self.heading.steered(force, observation);
        let rate = if self.speed.fixed() {
            across(turned, observation.velocity)
        } else {
            add(turned, self.speed.call(observation))
        };
        (rate, spun)
    }

    /// Maps unit increments on the command and on the slot's state onto
    /// the increments of the command, the state, and the spin.
    pub fn kicked(&self, commands: V3, forces: V3, observation: &Observation) -> (V3, V3, V3) {
        let (command, force) = self.noise.amplitudes(observation);
        let (turned, spun) = self.heading.kicked(
            scale(across(commands, observation.velocity), command),
            observation,
        );
        (
            add(turned, self.speed.kicked(commands, observation)),
            scale(forces, force),
            spun,
        )
    }
}
