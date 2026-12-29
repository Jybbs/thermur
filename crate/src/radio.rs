//! Carries each drone's state to the others over the link `Radio` sets out,
//! keeping in each receiver's table what it last heard of each sender, as
//! `Radio.heard`, `Radio.delivered`, and `Inbox.from_broadcast` do.

use crate::key::{Key, fold_in, uniform_at};
use crate::vector::{V3, norm, sub};
use num_traits::AsPrimitive;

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

impl Packets<'_> {
    /// Checks range and packet loss at the time of broadcast.
    fn arrived(&self, receiver: usize, sender: usize, radio: &Radio) -> bool {
        let positions = &self.broadcast.positions;
        let keep_below: f32 = (1.0 - radio.loss).as_();
        sender != receiver
            && norm(sub(positions[sender], positions[receiver])) <= radio.range_m
            && Radio::draw(self.stepped, receiver, sender) < keep_below
    }

    /// Lists each member's senders and the drones beside the receiver on the curve.
    fn candidates(
        &self,
        receiver: usize,
        senders: &[usize],
        arrived: &[bool],
        curve: &[usize],
        rank: usize,
    ) -> Vec<usize> {
        let slots = senders.len();
        let mut found = Vec::with_capacity(slots * slots + slots);
        for (&member, &heard) in senders.iter().zip(arrived) {
            if heard {
                found.extend_from_slice(&self.listed[member * slots..(member + 1) * slots]);
            } else {
                found.extend(std::iter::repeat_n(receiver, slots));
            }
        }
        for offset in 0..slots {
            let place = (rank + offset).saturating_sub(slots / 2);
            found.push(curve[place.min(curve.len() - 1)]);
        }
        found
    }
}

/// Upper bound on one lane's radio history allocation (`lists` and `sent`),
/// in bytes, keeping oversized timings from exhausting memory.
const MAX_HISTORY_BYTES: usize = 512 * 1024 * 1024;

/// Converts a finite nonnegative step count rounded to nearest-even into
/// `i64`, rejecting values that overflow or saturate `i64`.
pub fn rounded_steps(value: f64) -> Result<i64, &'static str> {
    const LIMIT: f64 = 9_223_372_036_854_775_808.0;
    let rounded = value.round_ties_even();
    if !rounded.is_finite() || rounded < 0.0 || rounded >= LIMIT {
        return Err("Radio timing exceeds supported step range");
    }
    Ok(rounded.as_())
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
    /// Counts the steps `delay_s` spans, rejecting non-finite, negative, or
    /// overflowing timings.
    pub fn delay_steps(&self, step_s: f64) -> Result<i64, &'static str> {
        if !step_s.is_finite() || step_s <= 0.0 || !self.delay_s.is_finite() || self.delay_s < 0.0 {
            return Err("Invalid radio timing, hold period, or table capacity");
        }
        rounded_steps(self.delay_s / step_s)
    }

    /// Counts the steps between two packets, at least one, rejecting
    /// non-finite, non-positive, or overflowing timings.
    pub fn period_steps(&self, step_s: f64) -> Result<i64, &'static str> {
        if !step_s.is_finite() || step_s <= 0.0 || !self.rate_hz.is_finite() || self.rate_hz <= 0.0
        {
            return Err("Invalid radio timing, hold period, or table capacity");
        }
        rounded_steps(1.0 / (self.rate_hz * step_s)).map(|period| period.max(1))
    }

    /// Counts the steps a receiver keeps hearing a silent sender, rejecting
    /// hold counts below one or products that overflow `i64`.
    pub fn holding_steps(&self, step_s: f64) -> Result<i64, &'static str> {
        if self.hold_periods < 1 {
            return Err("Invalid radio timing, hold period, or table capacity");
        }
        let period = self.period_steps(step_s)?;
        self.hold_periods
            .checked_mul(period)
            .ok_or("Radio hold duration overflows i64")
    }

    /// Draws the number the packet from `sender` to `receiver` at a step
    /// compares with the loss, `stepped` being the key folded from it.
    fn draw(stepped: Key, receiver: usize, sender: usize) -> f32 {
        let index = |drone| u32::try_from(drone).expect("validated drone count");
        uniform_at(fold_in(fold_in(stepped, index(receiver)), index(sender)), 0)
    }

    /// Computes the bytes one lane's radio history (`lists` and `sent`)
    /// allocates for `drones` across `kept` steps, rejecting capacity
    /// overflows or allocations past `MAX_HISTORY_BYTES`.
    pub fn history_bytes(&self, drones: usize, kept: usize) -> Result<usize, &'static str> {
        let max_vec_bytes = usize::try_from(isize::MAX).unwrap_or(usize::MAX);
        let table = drones
            .checked_mul(self.slots)
            .ok_or("Radio table size overflows capacity")?;
        let width = self
            .slots
            .checked_mul(self.slots)
            .and_then(|sq| sq.checked_add(self.slots))
            .and_then(|sum| sum.checked_add(self.slots))
            .ok_or("Radio candidate width overflows capacity")?;
        let width_bytes = width
            .checked_mul(size_of::<usize>())
            .filter(|&bytes| bytes <= max_vec_bytes)
            .ok_or("Radio candidate width exceeds allocation capacity")?;
        let _ = table
            .checked_mul(size_of::<V3>())
            .filter(|&bytes| bytes <= max_vec_bytes)
            .ok_or("Radio table exceeds allocation capacity")?;
        let lists_header = kept
            .checked_mul(size_of::<Vec<usize>>())
            .filter(|&bytes| bytes <= max_vec_bytes)
            .ok_or("Radio history exceeds allocation capacity")?;
        let sent_header = kept
            .checked_mul(size_of::<Swarm>())
            .filter(|&bytes| bytes <= max_vec_bytes)
            .ok_or("Radio history exceeds allocation capacity")?;
        let list_row = table
            .checked_mul(size_of::<usize>())
            .filter(|&bytes| bytes <= max_vec_bytes)
            .ok_or("Radio table exceeds allocation capacity")?;
        let lists_data = list_row
            .checked_mul(kept)
            .ok_or("Radio history exceeds allocation capacity")?;
        let swarm_row = drones
            .checked_mul(5)
            .and_then(|vecs| vecs.checked_mul(size_of::<V3>()))
            .filter(|&bytes| bytes <= max_vec_bytes)
            .ok_or("Radio swarm buffer exceeds allocation capacity")?;
        let sent_data = swarm_row
            .checked_mul(kept)
            .ok_or("Radio history exceeds allocation capacity")?;
        lists_header
            .checked_add(sent_header)
            .and_then(|sum| sum.checked_add(lists_data))
            .and_then(|sum| sum.checked_add(sent_data))
            .filter(|&bytes| bytes <= MAX_HISTORY_BYTES && width_bytes <= MAX_HISTORY_BYTES)
            .ok_or("Radio history exceeds allocation capacity")
    }

    /// Validates the link's timing, hold duration, capacity, and per-lane
    /// history allocation size for `drones`, returning its history length.
    pub fn history_len(&self, drones: usize, lag: i64, step_s: f64) -> Result<usize, &'static str> {
        if self.slots == 0 || lag < 0 {
            return Err("Invalid radio timing, hold period, or table capacity");
        }
        let delay = self.delay_steps(step_s)?;
        let _ = self.holding_steps(step_s)?;
        let kept = delay
            .checked_add(lag)
            .and_then(|total| total.checked_add(1))
            .and_then(|total| usize::try_from(total).ok())
            .filter(|&kept| kept > 0)
            .ok_or("Radio history length must be positive")?;
        let _ = self.history_bytes(drones, kept)?;
        Ok(kept)
    }

    /// Builds what every drone heard at launch and the broadcasts kept.
    pub fn opened(
        &self,
        flock: &Swarm,
        lag: i64,
        step_s: f64,
    ) -> Result<(Inbox, Vec<Swarm>), &'static str> {
        let drones = flock.len();
        let kept = self.history_len(drones, lag, step_s)?;
        let (found, heard) = gridded(&flock.positions, self.range_m, self.slots);
        let senders: Vec<usize> = (0..drones * self.slots)
            .map(|at| {
                if heard[at] {
                    found[at]
                } else {
                    at / self.slots
                }
            })
            .collect();
        let pick = |values: &[V3]| {
            senders
                .iter()
                .map(|&sender| values[sender])
                .collect::<Vec<_>>()
        };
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
        Ok((inbox, vec![flock.clone(); kept]))
    }

    /// Keeps `flock`'s broadcast and each table's senders at `step`, then
    /// delivers the broadcasts sent `delay_s` earlier where a packet falls.
    pub fn heard(
        &self,
        flock: &Swarm,
        inbox: &mut Inbox,
        key: Key,
        sent: &mut [Swarm],
        step: u32,
        step_s: f64,
    ) -> Result<(), &'static str> {
        if sent.is_empty() || inbox.lists.len() != sent.len() {
            return Err("Radio history must be nonempty");
        }
        let period = self.period_steps(step_s)?;
        let delay = self.delay_steps(step_s)?;
        let holding = self.holding_steps(step_s)?;
        let stepped = fold_in(key, step);
        let step = i64::from(step);
        let kept = i64::try_from(sent.len()).map_err(|_| "Radio history length exceeds i64")?;
        let at = |moment: i64| {
            usize::try_from(moment.rem_euclid(kept)).expect("index within nonempty history")
        };
        sent[at(step)] = flock.clone();
        inbox.lists[at(step)] = inbox.senders.clone();
        if step.rem_euclid(period) == 0 {
            let late = step
                .checked_sub(delay)
                .ok_or("Radio delay step underflows i64")?;
            let next = step.checked_add(1).ok_or("Radio step overflows i64")?;
            let listed = inbox.lists[at(late)].clone();
            let packets = Packets {
                broadcast: &sent[at(late)],
                // The ring spans the delay and lag, so its oldest entry follows the newest.
                earlier: &sent[at(next)],
                listed: &listed,
                stepped,
            };
            self.delivered(&packets, flock, inbox, step, holding);
        }
        Ok(())
    }

    /// Delivers the packet falling at `step` to each receiver from each
    /// sender its table holds, each sender the members it hears list, and
    /// the drones beside it along the Z-order curve, keeping the `slots`
    /// nearest by the positions it heard, and hearing a sender for
    /// `holding` steps after its last packet.
    fn delivered(
        &self,
        packets: &Packets,
        flock: &Swarm,
        inbox: &mut Inbox,
        step: i64,
        holding: i64,
    ) {
        let broadcast = packets.broadcast;
        let drones = flock.len();
        let slots = self.slots;
        let curve = zorder(&broadcast.positions);
        let mut rank = vec![0usize; drones];
        for (place, &drone) in curve.iter().enumerate() {
            rank[drone] = place;
        }
        let width = slots + slots * slots + slots;
        let old = inbox.clone();
        for receiver in 0..drones {
            let row = receiver * slots;
            let members: Vec<bool> = (0..slots)
                .map(|slot| packets.arrived(receiver, old.senders[row + slot], self))
                .collect();
            let mut candidates = Vec::with_capacity(width);
            let mut fresh = Vec::with_capacity(width);
            let mut alive = Vec::with_capacity(width);
            for slot in 0..slots {
                candidates.push(old.senders[row + slot]);
                fresh.push(members[slot]);
                alive.push(
                    members[slot]
                        || old.heard[row + slot] && step - old.received[row + slot] < holding,
                );
            }
            for sender in packets.candidates(
                receiver,
                &old.senders[row..row + slots],
                &members,
                &curve,
                rank[receiver],
            ) {
                let came = packets.arrived(receiver, sender, self);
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
                    inbox.delayed[target] = packets.earlier.velocities[sender];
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
                let step: i32 = ((position[axis] - low[axis]) * 1023.0 / divisor).as_();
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
            if let Some(&(_, sender)) = near.get(rank) {
                found.push(sender);
                heard.push(true);
            } else {
                found.push(taker);
                heard.push(false);
            }
        }
    }
    (found, heard)
}

#[cfg(test)]
mod tests {
    use super::{Radio, Swarm};

    #[test]
    fn delayed_velocity_includes_the_lag_after_the_history_wraps() {
        let radio = Radio {
            delay_s: 2.0,
            hold_periods: 1,
            loss: 0.0,
            range_m: 10.0,
            rate_hz: 1.0,
            slots: 1,
        };
        let mut flock = Swarm {
            positions: vec![[0.0; 3], [1.0; 3]],
            velocities: vec![[0.0; 3]; 2],
            forces: vec![[0.0; 3]; 2],
            spins: vec![[0.0; 3]; 2],
            ..Swarm::default()
        };
        let (mut inbox, mut sent) = radio
            .opened(&flock, 1, 1.0)
            .expect("valid radio settings open history");
        for step in 0_u16..8 {
            flock.velocities[1] = [f32::from(step); 3];
            radio
                .heard(&flock, &mut inbox, [0; 2], &mut sent, u32::from(step), 1.0)
                .expect("nonempty radio history hears packets");
            assert_eq!(inbox.velocities[0], [f32::from(step.saturating_sub(2)); 3]);
            assert_eq!(inbox.delayed[0], [f32::from(step.saturating_sub(3)); 3]);
        }
    }

    #[test]
    fn opened_and_heard_reject_invalid_timing_and_empty_history() {
        let flock = Swarm {
            positions: vec![[0.0; 3], [1.0; 3]],
            velocities: vec![[0.0; 3]; 2],
            forces: vec![[0.0; 3]; 2],
            spins: vec![[0.0; 3]; 2],
            ..Swarm::default()
        };
        let negative_delay = Radio {
            delay_s: -1.0,
            hold_periods: 1,
            loss: 0.0,
            range_m: 10.0,
            rate_hz: 1.0,
            slots: 1,
        };
        assert!(negative_delay.opened(&flock, 0, 1.0).is_err());

        let valid = Radio {
            delay_s: 0.0,
            ..negative_delay
        };
        assert!(valid.opened(&flock, -1, 1.0).is_err());
        assert!(valid.opened(&flock, 0, 0.0).is_err());

        let (mut inbox, mut sent) = valid
            .opened(&flock, 0, 1.0)
            .expect("zero delay, lag, and minimum hold_periods=1 open history");
        assert!(
            valid
                .heard(&flock, &mut inbox, [0; 2], &mut sent, 0, 1.0)
                .is_ok()
        );
        assert!(
            valid
                .heard(&flock, &mut inbox, [0; 2], &mut [], 0, 1.0)
                .is_err()
        );

        let zero_hold = Radio {
            hold_periods: 0,
            ..valid
        };
        assert!(zero_hold.holding_steps(1.0).is_err());
        assert!(zero_hold.opened(&flock, 0, 1.0).is_err());
        assert!(
            zero_hold
                .heard(&flock, &mut inbox, [0; 2], &mut sent, 0, 1.0)
                .is_err()
        );

        let oversized_delay = Radio {
            delay_s: 2.0_f64.powi(54),
            ..valid
        };
        assert!(oversized_delay.history_len(flock.len(), 0, 0.02).is_err());
        assert!(oversized_delay.opened(&flock, 0, 0.02).is_err());

        let overflowing_hold = Radio {
            hold_periods: 1_i64 << 62,
            rate_hz: 25.0,
            ..valid
        };
        assert!(overflowing_hold.holding_steps(0.02).is_err());
        assert!(overflowing_hold.opened(&flock, 0, 0.02).is_err());
        assert!(
            overflowing_hold
                .heard(&flock, &mut inbox, [0; 2], &mut sent, 0, 0.02)
                .is_err()
        );
    }
}
