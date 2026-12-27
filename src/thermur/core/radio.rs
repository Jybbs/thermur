//! Carries each drone's state to the others over the link `Radio` sets out,
//! keeping in each receiver's table what it last heard of each sender, as
//! `Radio.heard`, `Radio.delivered`, and `Inbox.from_broadcast` do.

use crate::random::{fold_in, uniform, Key};
use crate::vector::{norm, sub, V3};

/// The state of every drone, each array one row per drone.
#[derive(Clone, Default)]
pub struct Swarm {
    pub commands: Vec<V3>,
    pub forces: Vec<V3>,
    pub positions: Vec<V3>,
    pub spins: Vec<V3>,
    pub velocities: Vec<V3>,
}

impl Swarm {
    /// Counts the drones.
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    /// Tells whether the swarm holds no drone.
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }
}

/// What each receiver holds of each sender in its table, each array laid
/// out receiver by receiver, `slots` entries apiece.
#[derive(Clone, Default)]
pub struct Inbox {
    pub delayed: Vec<V3>,
    pub forces: Vec<V3>,
    pub heard: Vec<bool>,
    pub lists: Vec<Vec<usize>>,
    pub positions: Vec<V3>,
    pub received: Vec<i64>,
    pub senders: Vec<usize>,
    pub spins: Vec<V3>,
    pub velocities: Vec<V3>,
}

/// The broadcasts one packet delivers, sent `delay_s` before it falls.
#[derive(Clone, Copy)]
struct Packets<'a> {
    /// The state each drone sent.
    broadcast: &'a Swarm,
    /// The state each drone held `Composite.lag_s` before it sent.
    earlier: &'a Swarm,
    /// The senders each drone's table held as it sent, drone by drone.
    listed: &'a [usize],
    /// The key each packet's loss derives from, folded from the step.
    stepped: Key,
}

/// The link's settings, as `Radio` holds them.
#[derive(Clone, Copy)]
pub struct Radio {
    pub delay_s: f64,
    pub hold_periods: i64,
    pub loss: f64,
    pub range_m: f32,
    pub rate_hz: f64,
    pub slots: usize,
}

impl Radio {
    /// Counts the steps `delay_s` spans.
    pub fn delay_steps(&self, step_s: f64) -> i64 {
        (self.delay_s / step_s).round_ties_even() as i64
    }

    /// Counts the steps between two packets, at least one.
    pub fn period_steps(&self, step_s: f64) -> i64 {
        ((1.0 / (self.rate_hz * step_s)).round_ties_even() as i64).max(1)
    }

    /// Draws the number the packet from `sender` to `receiver` at a step
    /// compares with the loss, `stepped` being the key folded from it.
    fn draw(stepped: Key, receiver: usize, sender: usize) -> f32 {
        uniform(fold_in(fold_in(stepped, receiver as u32), sender as u32), 0)
    }

    /// Builds what every drone heard at launch and the broadcasts kept.
    pub fn opened(&self, flock: &Swarm, lag: i64, step_s: f64) -> (Inbox, Vec<Swarm>) {
        let kept = (self.delay_steps(step_s) + lag + 1) as usize;
        let drones = flock.len();
        let (found, heard) = gridded(&flock.positions, self.range_m, self.slots);
        let senders: Vec<usize> = (0..drones * self.slots)
            .map(|at| if heard[at] { found[at] } else { at / self.slots })
            .collect();
        let pick = |values: &[V3]| senders.iter().map(|&sender| values[sender]).collect::<Vec<_>>();
        let inbox = Inbox {
            delayed: pick(&flock.velocities),
            forces: pick(&flock.forces),
            heard,
            lists: vec![senders.clone(); kept],
            positions: pick(&flock.positions),
            received: vec![0; senders.len()],
            senders: senders.clone(),
            spins: pick(&flock.spins),
            velocities: pick(&flock.velocities),
        };
        (inbox, vec![flock.clone(); kept])
    }

    /// Keeps `flock`'s broadcast and each table's senders at `step`, then
    /// delivers the broadcasts sent `delay_s` earlier where a packet falls.
    pub fn heard(
        &self,
        flock: &Swarm,
        inbox: &mut Inbox,
        key: Key,
        lag: i64,
        sent: &mut [Swarm],
        step: i64,
        step_s: f64,
    ) {
        let kept = sent.len() as i64;
        let at = |moment: i64| moment.rem_euclid(kept) as usize;
        sent[at(step)] = flock.clone();
        inbox.lists[at(step)] = inbox.senders.clone();
        if step.rem_euclid(self.period_steps(step_s)) == 0 {
            let late = step - self.delay_steps(step_s);
            let listed = inbox.lists[at(late)].clone();
            let packets = Packets {
                broadcast: &sent[at(late)],
                earlier: &sent[at(late - lag)],
                listed: &listed,
                stepped: fold_in(key, step as u32),
            };
            self.delivered(&packets, flock, inbox, step, self.hold_periods * self.period_steps(step_s));
        }
    }

    /// Delivers the packet falling at `step` to each receiver from each
    /// sender its table holds, each sender the members it hears list, and
    /// the drones beside it along the Z-order curve, keeping the `slots`
    /// nearest by the positions it heard, and hearing a sender for
    /// `holding` steps after its last packet.
    fn delivered(&self, packets: &Packets, flock: &Swarm, inbox: &mut Inbox, step: i64, holding: i64) {
        let Packets { broadcast, earlier, listed, stepped } = *packets;
        let drones = flock.len();
        let slots = self.slots;
        let keep_below = (1.0 - self.loss) as f32;
        let arrived = |receiver: usize, sender: usize| {
            norm(sub(broadcast.positions[sender], broadcast.positions[receiver])) <= self.range_m
                && Self::draw(stepped, receiver, sender) < keep_below
                && sender != receiver
        };
        let curve = zorder(&broadcast.positions);
        let mut rank = vec![0usize; drones];
        for (place, &drone) in curve.iter().enumerate() {
            rank[drone] = place;
        }
        let width = slots + slots * slots + slots;
        let old = inbox.clone();
        for receiver in 0..drones {
            let row = receiver * slots;
            let members: Vec<bool> =
                (0..slots).map(|slot| arrived(receiver, old.senders[row + slot])).collect();
            let mut candidates = Vec::with_capacity(width);
            let mut fresh = Vec::with_capacity(width);
            let mut alive = Vec::with_capacity(width);
            for slot in 0..slots {
                candidates.push(old.senders[row + slot]);
                fresh.push(members[slot]);
                alive.push(
                    members[slot] || old.heard[row + slot] && step - old.received[row + slot] < holding,
                );
            }
            let mut found = Vec::with_capacity(slots * slots + slots);
            for slot in 0..slots {
                let member = old.senders[row + slot];
                for entry in 0..slots {
                    found.push(if members[slot] { listed[member * slots + entry] } else { receiver });
                }
            }
            for offset in 0..slots {
                let place = (rank[receiver] + offset) as i64 - (slots / 2) as i64;
                found.push(curve[place.clamp(0, drones as i64 - 1) as usize]);
            }
            for &sender in &found {
                let came = arrived(receiver, sender);
                candidates.push(sender);
                fresh.push(came);
                alive.push(came);
            }
            let marked: Vec<usize> = candidates
                .iter()
                .zip(&alive)
                .map(|(&sender, &live)| if live { sender } else { drones })
                .collect();
            let (ids, first) = unique(&marked, drones);
            let fresh: Vec<bool> = first.iter().map(|&at| fresh[at]).collect();
            let slot: Vec<usize> = first.iter().map(|&at| at.min(slots - 1)).collect();
            let distances: Vec<f32> = ids
                .iter()
                .enumerate()
                .map(|(at, &id)| {
                    if id < drones {
                        let heard = if fresh[at] {
                            broadcast.positions[id]
                        } else {
                            old.positions[row + slot[at]]
                        };
                        norm(sub(heard, flock.positions[receiver]))
                    } else {
                        f32::INFINITY
                    }
                })
                .collect();
            let (picked, kept) = closest(slots, &distances);
            for (rank_at, (&at, &filled)) in picked.iter().zip(&kept).enumerate() {
                let target = row + rank_at;
                let sender = if filled { ids[at] } else { receiver };
                let taken = fresh[at];
                let held = row + slot[at];
                inbox.senders[target] = sender;
                inbox.heard[target] = filled;
                if taken {
                    inbox.delayed[target] = earlier.velocities[sender];
                    inbox.forces[target] = broadcast.forces[sender];
                    inbox.positions[target] = broadcast.positions[sender];
                    inbox.received[target] = step;
                    inbox.spins[target] = broadcast.spins[sender];
                    inbox.velocities[target] = broadcast.velocities[sender];
                } else {
                    inbox.delayed[target] = old.delayed[held];
                    inbox.forces[target] = old.forces[held];
                    inbox.positions[target] = old.positions[held];
                    inbox.received[target] = old.received[held];
                    inbox.spins[target] = old.spins[held];
                    inbox.velocities[target] = old.velocities[held];
                }
            }
        }
    }
}

/// Finds the `count` smallest of `distances`, the lower place first among
/// equals, as `lax.top_k` on their negatives does.
///
/// Returns each rank's place, and whether a finite distance fills it.
pub fn closest(count: usize, distances: &[f32]) -> (Vec<usize>, Vec<bool>) {
    let mut order: Vec<usize> = (0..distances.len()).collect();
    order.sort_by(|&a, &b| distances[a].total_cmp(&distances[b]).then(a.cmp(&b)));
    order.truncate(count);
    let filled = order.iter().map(|&at| distances[at].is_finite()).collect();
    (order, filled)
}

/// Finds the sorted unique values of `values` and the first place each
/// sits, padding to the row's length with `fill` and the place of the
/// smallest value, as `jnp.unique(..., size=..., fill_value=...,
/// return_index=True)` does.
fn unique(values: &[usize], fill: usize) -> (Vec<usize>, Vec<usize>) {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by_key(|&at| (values[at], at));
    let mut ids = Vec::with_capacity(values.len());
    let mut first = Vec::with_capacity(values.len());
    for (place, &at) in order.iter().enumerate() {
        if place == 0 || values[at] != values[order[place - 1]] {
            ids.push(values[at]);
            first.push(at);
        }
    }
    while ids.len() < values.len() {
        ids.push(fill);
        first.push(order[0]);
    }
    (ids, first)
}

/// Orders the drones along the Z-order curve through `positions`, each axis
/// cut into 1,024 steps across their extent, ties keeping the lower index
/// first.
pub fn zorder(positions: &[V3]) -> Vec<usize> {
    let mut low = [f32::INFINITY; 3];
    let mut high = [f32::NEG_INFINITY; 3];
    for position in positions {
        for axis in 0..3 {
            low[axis] = low[axis].min(position[axis]);
            high[axis] = high[axis].max(position[axis]);
        }
    }
    let codes: Vec<i64> = positions
        .iter()
        .map(|position| {
            let mut code = 0i64;
            for axis in 0..3 {
                let span = high[axis] - low[axis];
                let divisor = if span > 0.0 { span } else { 1.0 };
                let step = ((position[axis] - low[axis]) * 1023.0 / divisor) as i32;
                for bit in 0..10 {
                    code += i64::from(step >> bit & 1) << (3 * bit + axis);
                }
            }
            code
        })
        .collect();
    let mut order: Vec<usize> = (0..positions.len()).collect();
    order.sort_by_key(|&at| codes[at]);
    order
}

/// Finds the `slots` nearest other drones within `range_m` of each drone,
/// the nearer first and the lower index first among equals, as `gridded`
/// does.
///
/// Returns each rank's sender and whether one fills it, laid out drone by
/// drone.
pub fn gridded(positions: &[V3], range_m: f32, slots: usize) -> (Vec<usize>, Vec<bool>) {
    let drones = positions.len();
    let mut found = Vec::with_capacity(drones * slots);
    let mut heard = Vec::with_capacity(drones * slots);
    for taker in 0..drones {
        let mut near: Vec<(f32, usize)> = (0..drones)
            .filter(|&sender| sender != taker)
            .map(|sender| (norm(sub(positions[taker], positions[sender])), sender))
            .filter(|&(apart, _)| apart <= range_m)
            .collect();
        near.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        for rank in 0..slots {
            match near.get(rank) {
                Some(&(_, sender)) => {
                    found.push(sender);
                    heard.push(true);
                }
                None => {
                    found.push(taker);
                    heard.push(false);
                }
            }
        }
    }
    (found, heard)
}
