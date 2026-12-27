//! Launches and flies one flock per seed and turn lane, sensing, stepping,
//! and turning as `Flight.flown`, `kept`, and `stepped` do, from the keys
//! one seed gives.

use crate::air::Air;
use crate::brownian::Path;
use crate::radio::{closest, Inbox, Radio, Swarm};
use crate::random::{fold_in, normal, seeded, split, uniform, Key};
use crate::slots::{Composite, Observation};
use crate::vector::{add, cross, divide, dot, norm, scale, sub, unit, V3, ZERO};

/// What a flight reads of its plan, each value as `Plan` derives it.
#[derive(Clone)]
pub struct Course {
    pub axes: [f32; 3],
    pub center_m: [f32; 3],
    pub course_deg: f32,
    pub cruise_m_s: f32,
    pub drones: usize,
    pub duration_s: f64,
    pub frame_every: usize,
    pub neighbors: usize,
    pub reach_m: f32,
    pub resolution_s: f64,
    pub scatter_deg: f32,
    pub seed: i32,
    pub seeds: usize,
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
    path: Path,
    radio_key: Key,
    sent: Vec<Swarm>,
    pub turn: Turn,
    turning: bool,
}

/// Points a horizontal unit vector `degrees` counterclockwise from east.
fn horizontal(degrees: f32) -> V3 {
    let angle = degrees.to_radians();
    [angle.cos(), angle.sin(), 0.0]
}

/// Draws the launch `Plan.launched` draws from `key`.
pub fn launched(course: &Course, key: Key) -> Swarm {
    let (where_key, heading_key) = (split(key, 0), split(key, 1));
    let product = course.axes.iter().product::<f32>().cbrt();
    let lengths = course.axes.map(|axis| axis / product);
    let scale_m = course.spacing_m * (course.drones as f32 * 3.0 / (4.0 * std::f32::consts::PI)).cbrt();
    let heading = horizontal(course.course_deg);
    let basis = [heading, horizontal(course.course_deg + 90.0), [0.0, 0.0, 1.0]];
    let scatter = course.scatter_deg.to_radians();
    let mut flock = Swarm::default();
    for drone in 0..course.drones {
        let draws: [f32; 3] =
            std::array::from_fn(|axis| normal(where_key, (drone * 3 + axis) as u64) * lengths[axis] * scale_m);
        let mut offset = (0..3).fold(ZERO, |sum, axis| add(sum, scale(basis[axis], draws[axis])));
        let reach = norm([offset[0], offset[1], 0.0]);
        let shrink = 1.0_f32.min(course.reach_m / reach.max(f32::MIN_POSITIVE));
        offset[0] *= shrink;
        offset[1] *= shrink;
        let tilt: V3 = std::array::from_fn(|axis| normal(heading_key, (drone * 3 + axis) as u64) * scatter);
        let mut velocity = scale(unit(add(heading, tilt)), course.cruise_m_s);
        let position = add(course.center_m, offset);
        if position[2] < 0.0 {
            velocity[2] = velocity[2].abs();
        }
        flock.commands.push(velocity);
        flock.forces.push(ZERO);
        flock.positions.push([position[0], position[1], position[2].max(0.0)]);
        flock.spins.push(ZERO);
        flock.velocities.push(velocity);
    }
    flock
}

/// Builds what every drone senses from its `count` nearest heard senders,
/// as `Observation.sensed` does, with the air at each drone.
pub fn sensed(air: &Air, count: usize, cruise: f32, flock: &Swarm, inbox: &Inbox, t: f32) -> Vec<Observation> {
    let slots = inbox.senders.len() / flock.len().max(1);
    let channels = ["excess", "u", "v", "w"].map(|name| air.channel(name));
    (0..flock.len())
        .map(|drone| {
            let own = flock.positions[drone];
            let row = drone * slots;
            let apart: Vec<V3> = (0..slots).map(|slot| sub(inbox.positions[row + slot], own)).collect();
            let distances: Vec<f32> = (0..slots)
                .map(|slot| if inbox.heard[row + slot] { norm(apart[slot]) } else { f32::INFINITY })
                .collect();
            let (indices, filled) = closest(count, &distances);
            let told = |held: &[V3], mine: V3| -> Vec<V3> {
                indices
                    .iter()
                    .zip(&filled)
                    .map(|(&slot, &found)| if found { held[row + slot] } else { mine })
                    .collect()
            };
            let offsets: Vec<V3> = told(&inbox.positions, own).into_iter().map(|at| sub(at, own)).collect();
            let heard_offsets: Vec<V3> = (0..slots)
                .map(|slot| if inbox.heard[row + slot] { apart[slot] } else { ZERO })
                .collect();
            let heard_count = (0..slots).filter(|&slot| inbox.heard[row + slot]).count();
            let bearing_sum = (0..slots)
                .filter(|&slot| inbox.heard[row + slot])
                .fold(ZERO, |sum, slot| add(sum, unit(apart[slot])));
            let readings = air.sampled(own, t);
            let read = |place: Option<usize>| place.map_or(0.0, |at| readings[at]);
            Observation {
                centrality: norm(bearing_sum) / heard_count.max(1) as f32,
                cruise,
                delayed: told(&inbox.delayed, flock.commands[drone]),
                distances: offsets.iter().map(|&offset| norm(offset)).collect(),
                excess: read(channels[0]),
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
                wind: [read(channels[1]), read(channels[2]), read(channels[3])],
            }
        })
        .collect()
}

/// Moves one flock through one step, as `stepped` does, reading the
/// Brownian increment of the commands and the noise state off `path`.
pub fn stepped(
    air: &Air,
    controller: &Controller,
    course: &Course,
    flock: &Swarm,
    inbox: &Inbox,
    key: Key,
    path: &mut Path,
    t: f32,
) -> Swarm {
    let composite = &controller.composite;
    let step_s = course.step_s as f32;
    let mut observations = sensed(air, course.neighbors, course.cruise_m_s, flock, inbox, t);
    let t1 = t + step_s;
    let dt = t1 - t;
    let increments = path.increment(t, t1);
    let mut moved = Swarm::default();
    for (drone, observation) in observations.iter_mut().enumerate() {
        let (rate, spun) = composite.rates(observation);
        let shift = |leaf: usize| -> V3 { std::array::from_fn(|axis| increments[leaf][drone * 3 + axis]) };
        let (commands_kick, forces_kick, spins_kick) = composite.kicked(shift(0), shift(1), observation);
        let euler = |value: V3, drift: V3, kick: V3| add(value, add(scale(drift, dt), kick));
        let command = flock.commands[drone];
        let stepped_command = euler(command, rate, commands_kick);
        let spin = euler(flock.spins[drone], spun, spins_kick);
        let ground = add(flock.velocities[drone], observation.wind);
        let position = euler(flock.positions[drone], ground, ZERO);
        let velocity = euler(
            flock.velocities[drone],
            composite.plant.tracked(command, flock.velocities[drone]),
            ZERO,
        );
        let force = euler(flock.forces[drone], composite.noise.relaxation(observation), forces_kick);
        let turned = add(stepped_command, scale(cross(sub(spin, flock.spins[drone]), command), step_s));
        let speed = if composite.speed.fixed() {
            course.cruise_m_s
        } else {
            dot(stepped_command, unit(command))
        };
        moved.commands.push(composite.plant.held(scale(unit(turned), speed)));
        moved.forces.push(force);
        moved.positions.push([position[0], position[1], position[2].max(0.0)]);
        moved.spins.push(spin);
        moved.velocities.push(velocity);
    }
    for (drone, observation) in observations.iter().enumerate() {
        let mut held = observation.clone();
        held.force = moved.forces[drone];
        let turn = composite.roost.call(observation);
        moved.forces[drone] = composite.noise.excited(
            controller.radio.delay_s as f32,
            uniform(key, drone as u64),
            &held,
            step_s,
            turn,
        );
    }
    moved
}

impl Lane {
    /// Launches the flock `kept` flies under `key`, the key of one seed.
    pub fn opened(controller: &Controller, course: &Course, key: Key, turning: bool) -> Self {
        let flock = launched(course, split(key, 0));
        let lag = (controller.lag_s / course.step_s).round_ties_even() as i64;
        let (inbox, sent) = controller.radio.opened(&flock, lag, course.step_s);
        let span = (course.duration_s + course.step_s) as f32;
        Self {
            inbox,
            noise_key: split(key, 3),
            path: Path::new(split(key, 1), &[0, 1], course.drones * 3, span, course.resolution_s as f32),
            radio_key: split(key, 2),
            sent,
            turn: Turn {
                initiators: vec![false; course.drones],
                positions: flock.positions.clone(),
                reference: [1.0, 0.0, 0.0],
                step: -1,
            },
            flock,
            turning,
        }
    }

    /// Reads the flock the lane holds now.
    pub fn flock(&self) -> &Swarm {
        &self.flock
    }

    /// Advances the lane by one step, hearing over the radio, stepping, and
    /// turning the initiating flank where the plan sets a turn.
    pub fn advance(&mut self, air: &Air, controller: &Controller, course: &Course, step: i64) {
        let lag = (controller.lag_s / course.step_s).round_ties_even() as i64;
        controller.radio.heard(
            &self.flock,
            &mut self.inbox,
            self.radio_key,
            lag,
            &mut self.sent,
            step,
            course.step_s,
        );
        let step_s = course.step_s as f32;
        let t = step as f32 * step_s;
        let mut moved = stepped(
            air,
            controller,
            course,
            &self.flock,
            &self.inbox,
            fold_in(self.noise_key, step as u32),
            &mut self.path,
            t,
        );
        if course.turn_deg != 0.0 {
            self.turned(course, &mut moved, step);
        }
        self.flock = moved;
    }

    fn turned(&mut self, course: &Course, moved: &mut Swarm, step: i64) {
        let turn_step = (course.turn_at_s / course.step_s).round_ties_even() as i64;
        let ramp_s = course.turn_ramp_s * course.similarity;
        let turn_rad = course.turn_deg.to_radians();
        let omega = if ramp_s > 0.0 { (turn_rad / ramp_s) as f32 } else { 0.0 };
        if step == turn_step {
            let headings: Vec<V3> = self.flock.velocities.iter().map(|&velocity| unit(velocity)).collect();
            let mean = divide(
                headings.iter().fold(ZERO, |sum, &heading| add(sum, heading)),
                headings.len() as f32,
            );
            let side = if course.turn_deg >= 0.0 { 1.0 } else { -1.0 };
            let flank = scale(unit(cross([0.0, 0.0, 1.0], unit(mean))), side);
            let mut order: Vec<usize> = (0..headings.len()).collect();
            let along: Vec<f32> = self.flock.positions.iter().map(|&position| dot(position, flank)).collect();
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
        let elapsed = (step - turn_step + 1) as f32 * course.step_s as f32;
        let progress = if ramp_s > 0.0 {
            (elapsed / ramp_s as f32).clamp(0.0, 1.0)
        } else if step >= turn_step {
            1.0
        } else {
            0.0
        };
        let yaw = progress * turn_rad as f32;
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
            let ramping = active && ramp_s > 0.0 && elapsed <= ramp_s as f32;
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
    let root = seeded(course.seed);
    (0..course.seeds as u32).map(|index| split(root, index)).collect()
}
