//! Launches and flies one flock per seed and turn lane, sensing, stepping,
//! and turning as `Flight.flown`, `kept`, and `stepped` do, from the keys
//! one seed gives.

use crate::air::Air;
use crate::brownian::BrownianTree;
use crate::key::{Key, flight_keys, fold_in, seed, split, split_array, uniform_at};
use crate::launch::{LaunchSpec, launch};
use crate::radio::{Inbox, Radio, Swarm, closest};
use crate::slots::{Composite, Noise, Observation};
use crate::vector::{V3, ZERO, add, cross, divide, dot, norm, scale, sub, unit};
use num_traits::AsPrimitive;

/// What a flight reads of its plan, each value as `Plan` derives it.
#[derive(Clone)]
pub struct Course {
    pub axes: [f32; 3],
    pub center_m: [f32; 3],
    pub heading_deg: f32,
    pub cruise_m_s: f32,
    pub drones: usize,
    pub duration_s: f64,
    pub frame_every: usize,
    pub neighbors: usize,
    pub reach_m: f32,
    pub resolution_s: f64,
    pub scatter_deg: f32,
    pub seed: i64,
    pub seeds: u32,
    pub similarity: f64,
    pub spacing_m: f32,
    pub step_s: f64,
    pub turn_at_s: f64,
    pub turn_deg: f64,
    pub turn_initiators: usize,
    pub turn_ramp_s: f64,
}

/// The composite with the link and the age of the delayed velocities.
#[derive(Clone)]
pub struct Controller {
    pub composite: Composite,
    pub lag_s: f64,
    pub radio: Radio,
}

/// The initiating flank and the flock at the step that starts the turn.
#[derive(Clone)]
pub struct Turn {
    pub initiators: Vec<bool>,
    pub positions: Vec<V3>,
    pub reference: V3,
    pub step: i64,
}

/// One flock in flight, under one seed's keys and one turn lane.
pub struct Lane {
    flock: Swarm,
    inbox: Inbox,
    noise_key: Key,
    commands: BrownianTree,
    forces: Option<BrownianTree>,
    radio_key: Key,
    sent: Vec<Swarm>,
    pub turn: Turn,
    turning: bool,
}

/// Draws positions and commands with the same launch as the public binding.
fn launched(course: &Course, key: Key) -> Swarm {
    let (positions, velocities) = launch(
        key,
        LaunchSpec {
            axes: course.axes,
            center_m: course.center_m,
            course_deg: course.heading_deg,
            cruise_m_s: course.cruise_m_s,
            drones: u32::try_from(course.drones).expect("validated drone count"),
            reach_m: course.reach_m,
            scatter_deg: course.scatter_deg,
            spacing_m: course.spacing_m,
        },
    );
    let velocities = velocities.as_chunks::<3>().0.to_vec();
    Swarm {
        commands: velocities.clone(),
        forces: vec![ZERO; course.drones],
        positions: positions.as_chunks::<3>().0.to_vec(),
        spins: vec![ZERO; course.drones],
        velocities,
    }
}

/// Builds what every drone senses from its `count` nearest heard senders,
/// as `Observation.sensed` does, with the air at each drone.
pub fn sensed(
    air: &Air,
    count: usize,
    cruise: f32,
    flock: &Swarm,
    inbox: &Inbox,
    reads_excess: bool,
    t: f32,
) -> Result<Vec<Observation>, &'static str> {
    let slots = inbox.senders.len() / flock.len().max(1);
    let u = air.channel("u").ok_or("Air is missing the `u` channel")?;
    let v = air.channel("v").ok_or("Air is missing the `v` channel")?;
    let w = air.channel("w").ok_or("Air is missing the `w` channel")?;
    let excess = air.channel("excess");
    if reads_excess && excess.is_none() {
        return Err("Air is missing the `excess` channel");
    }
    Ok((0..flock.len())
        .map(|drone| {
            let own = flock.positions[drone];
            let row = drone * slots;
            let apart: Vec<V3> = (0..slots)
                .map(|slot| sub(inbox.positions[row + slot], own))
                .collect();
            let distances: Vec<f32> = (0..slots)
                .map(|slot| {
                    if inbox.heard[row + slot] {
                        norm(apart[slot])
                    } else {
                        f32::INFINITY
                    }
                })
                .collect();
            let (indices, filled) = closest(count, &distances);
            let told = |held: &[V3], mine: V3| -> Vec<V3> {
                indices
                    .iter()
                    .zip(&filled)
                    .map(|(&slot, &found)| if found { held[row + slot] } else { mine })
                    .collect()
            };
            let offsets: Vec<V3> = told(&inbox.positions, own)
                .into_iter()
                .map(|at| sub(at, own))
                .collect();
            let heard_offsets: Vec<V3> = (0..slots)
                .map(|slot| {
                    if inbox.heard[row + slot] {
                        apart[slot]
                    } else {
                        ZERO
                    }
                })
                .collect();
            let heard_count = (0..slots).filter(|&slot| inbox.heard[row + slot]).count();
            let bearing_sum = (0..slots)
                .filter(|&slot| inbox.heard[row + slot])
                .fold(ZERO, |sum, slot| add(sum, unit(apart[slot])));
            let divisor: f32 = heard_count.max(1).as_();
            let readings = air.sampled(own, t);
            Observation {
                centrality: norm(bearing_sum) / divisor,
                cruise,
                delayed: told(&inbox.delayed, flock.commands[drone]),
                distances: offsets.iter().map(|&offset| norm(offset)).collect(),
                excess: excess.map_or(0.0, |at| readings[at]),
                force: flock.forces[drone],
                forces: told(&inbox.forces, flock.forces[drone]),
                heard_distances: heard_offsets.iter().map(|&offset| norm(offset)).collect(),
                heard_offsets,
                neighbors: told(&inbox.velocities, flock.commands[drone]),
                offsets,
                position: own,
                spin: flock.spins[drone],
                spins: told(&inbox.spins, flock.spins[drone]),
                velocity: flock.commands[drone],
                weights: vec![0.0; count],
                wind: [readings[u], readings[v], readings[w]],
            }
        })
        .collect())
}

/// Moves one flock through one step, as `stepped` does, reading the
/// Brownian increment of the commands and the noise state off `path`.
impl Lane {
    fn stepped(
        &mut self,
        air: &Air,
        controller: &Controller,
        course: &Course,
        step: u32,
    ) -> Result<Swarm, &'static str> {
        let flock = &self.flock;
        let key = fold_in(self.noise_key, step);
        let composite = &controller.composite;
        let step_s: f32 = course.step_s.as_();
        let index: f32 = step.as_();
        let t = index * step_s;
        let mut observations = sensed(
            air,
            course.neighbors,
            course.cruise_m_s,
            flock,
            &self.inbox,
            composite.coupling.reads_excess(),
            t,
        )?;
        let t1 = index.mul_add(step_s, step_s);
        let dt = t1 - t;
        let commands = self.commands.flight_increments(course.step_s, step, 1)?;
        let forces = self
            .forces
            .as_mut()
            .map(|path| path.flight_increments(course.step_s, step, 1))
            .transpose()?;
        let mut moved = Swarm::default();
        for (drone, observation) in observations.iter_mut().enumerate() {
            let (rate, spin_rate) = composite.rates(observation);
            let shift = |leaf: &[f32]| -> V3 { leaf.as_chunks::<3>().0[drone] };
            let (commands_kick, forces_kick, spins_kick) = composite.kicked(
                shift(&commands),
                forces.as_deref().map_or(ZERO, shift),
                observation,
            );
            let euler = |value: V3, drift: V3, kick: V3| add(value, add(scale(drift, dt), kick));
            let command = flock.commands[drone];
            let stepped_command = euler(command, rate, commands_kick);
            let spin = euler(flock.spins[drone], spin_rate, spins_kick);
            let ground = add(flock.velocities[drone], observation.wind);
            let position = euler(flock.positions[drone], ground, ZERO);
            let velocity = euler(
                flock.velocities[drone],
                composite.plant.tracked(command, flock.velocities[drone]),
                ZERO,
            );
            let force = euler(
                flock.forces[drone],
                composite.noise.relaxation(observation),
                forces_kick,
            );
            let turned = add(
                stepped_command,
                scale(cross(sub(spin, flock.spins[drone]), command), step_s),
            );
            let speed = if composite.speed.fixed() {
                course.cruise_m_s
            } else {
                dot(stepped_command, unit(command))
            };
            moved
                .commands
                .push(composite.plant.held(scale(unit(turned), speed)));
            let force = if matches!(composite.noise, Noise::Zig(_)) {
                let turn = composite.roost.call(observation);
                observation.force = force;
                composite.noise.excited(
                    controller.radio.delay_s.as_(),
                    uniform_at(key, u32::try_from(drone).expect("validated drone count")),
                    observation,
                    step_s,
                    turn,
                )
            } else {
                force
            };
            moved.forces.push(force);
            moved
                .positions
                .push([position[0], position[1], position[2].max(0.0)]);
            moved.spins.push(spin);
            moved.velocities.push(velocity);
        }
        Ok(moved)
    }
    /// Launches the flock `kept` flies under `key`, the key of one seed.
    pub fn opened(
        controller: &Controller,
        course: &Course,
        key: Key,
        turning: bool,
    ) -> Result<Self, &'static str> {
        if !course.step_s.is_finite()
            || course.step_s <= 0.0
            || !controller.lag_s.is_finite()
            || controller.lag_s < 0.0
        {
            return Err("Invalid integrator step or controller lag");
        }
        let [launch_key, path_key, radio_key, noise_key] = flight_keys(key);
        let flock = launched(course, launch_key);
        let lag = crate::radio::rounded_steps(controller.lag_s / course.step_s)?;
        let (inbox, sent) = controller.radio.opened(&flock, lag, course.step_s)?;
        let [commands, forces, ..] = split_array::<5>(path_key);
        let tree = |key| {
            BrownianTree::new(
                key,
                course.drones * 3,
                0.0,
                course.duration_s + course.step_s,
                course.resolution_s,
            )
        };
        Ok(Self {
            inbox,
            noise_key,
            commands: tree(commands)?,
            // Only persistent noise applies Brownian increments to the force.
            forces: matches!(controller.composite.noise, Noise::Persistent { .. })
                .then(|| tree(forces))
                .transpose()?,
            radio_key,
            sent,
            turn: Turn {
                initiators: vec![false; course.drones],
                positions: flock.positions.clone(),
                reference: [1.0, 0.0, 0.0],
                step: -1,
            },
            flock,
            turning,
        })
    }

    /// Reads the flock the lane holds now.
    pub fn flock(&self) -> &Swarm {
        &self.flock
    }

    /// Advances the lane by one step, hearing over the radio, stepping, and
    /// turning the initiating flank where the plan sets a turn.
    pub fn advance(
        &mut self,
        air: &Air,
        controller: &Controller,
        course: &Course,
        step: u32,
    ) -> Result<(), &'static str> {
        controller.radio.heard(
            &self.flock,
            &mut self.inbox,
            self.radio_key,
            &mut self.sent,
            step,
            course.step_s,
        )?;
        let mut moved = self.stepped(air, controller, course, step)?;
        if course.turn_deg != 0.0 {
            self.turned(course, &mut moved, i64::from(step));
        }
        self.flock = moved;
        Ok(())
    }

    fn turned(&mut self, course: &Course, moved: &mut Swarm, step: i64) {
        let turn_step: i64 = (course.turn_at_s / course.step_s).round_ties_even().as_();
        let ramp_s = course.turn_ramp_s * course.similarity;
        let turn_rad = course.turn_deg.to_radians();
        let omega = if ramp_s > 0.0 {
            (turn_rad / ramp_s).as_()
        } else {
            0.0
        };
        if step == turn_step {
            let headings: Vec<V3> = self
                .flock
                .velocities
                .iter()
                .map(|&velocity| unit(velocity))
                .collect();
            let mean = divide(
                headings
                    .iter()
                    .fold(ZERO, |sum, &heading| add(sum, heading)),
                headings.len().as_(),
            );
            let side = if course.turn_deg >= 0.0 { 1.0 } else { -1.0 };
            let flank = scale(unit(cross([0.0, 0.0, 1.0], unit(mean))), side);
            let mut order: Vec<usize> = (0..headings.len()).collect();
            let along: Vec<f32> = self
                .flock
                .positions
                .iter()
                .map(|&position| dot(position, flank))
                .collect();
            order.sort_by(|&a, &b| along[a].total_cmp(&along[b]).then(a.cmp(&b)));
            let mut initiators = vec![false; headings.len()];
            for &drone in order.iter().take(course.turn_initiators) {
                initiators[drone] = true;
            }
            self.turn = Turn {
                initiators,
                positions: self.flock.positions.clone(),
                reference: unit(mean),
                step,
            };
        }
        let reference = self.turn.reference;
        let turn_age: f32 = (step - turn_step + 1).as_();
        let step_s: f32 = course.step_s.as_();
        let elapsed = turn_age * step_s;
        let duration: f32 = ramp_s.as_();
        let angle: f32 = turn_rad.as_();
        let progress = if ramp_s > 0.0 {
            (elapsed / duration).clamp(0.0, 1.0)
        } else if step >= turn_step {
            1.0
        } else {
            0.0
        };
        let yaw = progress * angle;
        let (sine, cosine) = yaw.sin_cos();
        let desired = scale(
            unit([
                cosine * reference[0] - sine * reference[1],
                sine * reference[0] + cosine * reference[1],
                reference[2],
            ]),
            course.cruise_m_s,
        );
        for drone in 0..moved.len() {
            let active = step >= turn_step && self.turning && self.turn.initiators[drone];
            let ramping = active && ramp_s > 0.0 && elapsed <= duration;
            if active {
                moved.commands[drone] = desired;
                moved.spins[drone] = if ramping { [0.0, 0.0, omega] } else { ZERO };
            }
        }
    }
}

/// Derives the key each seed's lanes fly under, as `split(key(seed),
/// seeds)` does.
pub fn seed_keys(course: &Course) -> Vec<Key> {
    split(seed(course.seed), course.seeds)
}
