//! Carries each drone's state to the others over the link `Radio` sets out,
//! keeping in each receiver's table what it last heard of each sender, as
//! `Radio.heard`, `Radio.delivered`, and `Inbox.from_broadcast` do.

use crate::key::{Key, fold_in, uniform_at};
use crate::vector::{V3, norm, sub};
use num_traits::AsPrimitive;
use std::collections::HashMap;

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
#[derive(Default)]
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

/// Mutable view of the receiver-table fields of `Inbox`, excluding `lists` so
/// packet delivery can read sender history without cloning it.
struct ReceiverTableMut<'a> {
    delayed: &'a mut [V3],
    forces: &'a mut [V3],
    heard: &'a mut [bool],
    positions: &'a mut [V3],
    received: &'a mut [i64],
    senders: &'a mut [usize],
    spins: &'a mut [V3],
    velocities: &'a mut [V3],
}

/// Reusable snapshot of one receiver's table entries read during packet
/// delivery, excluding `Inbox::lists` so delivery never duplicates sender
/// history.
struct ReceiverRow {
    delayed: Vec<V3>,
    forces: Vec<V3>,
    heard: Vec<bool>,
    positions: Vec<V3>,
    received: Vec<i64>,
    senders: Vec<usize>,
    spins: Vec<V3>,
    velocities: Vec<V3>,
}

impl ReceiverRow {
    /// Allocates reusable buffers sized for one receiver's `slots` entries.
    fn with_capacity(slots: usize) -> Self {
        Self {
            delayed: Vec::with_capacity(slots),
            forces: Vec::with_capacity(slots),
            heard: Vec::with_capacity(slots),
            positions: Vec::with_capacity(slots),
            received: Vec::with_capacity(slots),
            senders: Vec::with_capacity(slots),
            spins: Vec::with_capacity(slots),
            velocities: Vec::with_capacity(slots),
        }
    }

    /// Snapshots `range` from `table` into this row's reusable buffers.
    fn load(&mut self, table: &ReceiverTableMut<'_>, range: std::ops::Range<usize>) {
        self.delayed.clear();
        self.delayed
            .extend_from_slice(&table.delayed[range.clone()]);
        self.forces.clear();
        self.forces.extend_from_slice(&table.forces[range.clone()]);
        self.heard.clear();
        self.heard.extend_from_slice(&table.heard[range.clone()]);
        self.positions.clear();
        self.positions
            .extend_from_slice(&table.positions[range.clone()]);
        self.received.clear();
        self.received
            .extend_from_slice(&table.received[range.clone()]);
        self.senders.clear();
        self.senders
            .extend_from_slice(&table.senders[range.clone()]);
        self.spins.clear();
        self.spins.extend_from_slice(&table.spins[range.clone()]);
        self.velocities.clear();
        self.velocities.extend_from_slice(&table.velocities[range]);
    }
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
pub(crate) const MAX_HISTORY_BYTES: usize = 512 * 1024 * 1024;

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
        let current = at(step);
        let broadcast = &mut sent[current];
        broadcast.commands.clone_from(&flock.commands);
        broadcast.forces.clone_from(&flock.forces);
        broadcast.positions.clone_from(&flock.positions);
        broadcast.spins.clone_from(&flock.spins);
        broadcast.velocities.clone_from(&flock.velocities);
        inbox.lists[current].clone_from(&inbox.senders);
        if step.rem_euclid(period) == 0 {
            let late = step
                .checked_sub(delay)
                .ok_or("Radio delay step underflows i64")?;
            let next = step.checked_add(1).ok_or("Radio step overflows i64")?;
            let packets = Packets {
                broadcast: &sent[at(late)],
                // The ring spans the delay and lag, so its oldest entry follows the newest.
                earlier: &sent[at(next)],
                listed: &inbox.lists[at(late)],
                stepped,
            };
            let mut table = ReceiverTableMut {
                delayed: &mut inbox.delayed,
                forces: &mut inbox.forces,
                heard: &mut inbox.heard,
                positions: &mut inbox.positions,
                received: &mut inbox.received,
                senders: &mut inbox.senders,
                spins: &mut inbox.spins,
                velocities: &mut inbox.velocities,
            };
            self.delivered(&packets, flock, &mut table, step, holding);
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
        inbox: &mut ReceiverTableMut<'_>,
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
        let mut old = ReceiverRow::with_capacity(slots);
        for receiver in 0..drones {
            let row = receiver * slots;
            old.load(inbox, row..row + slots);
            let members: Vec<bool> = (0..slots)
                .map(|slot| packets.arrived(receiver, old.senders[slot], self))
                .collect();
            let mut candidates = Vec::with_capacity(width);
            let mut fresh = Vec::with_capacity(width);
            let mut alive = Vec::with_capacity(width);
            for slot in 0..slots {
                candidates.push(old.senders[slot]);
                fresh.push(members[slot]);
                alive.push(members[slot] || old.heard[slot] && step - old.received[slot] < holding);
            }
            for sender in
                packets.candidates(receiver, &old.senders, &members, &curve, rank[receiver])
            {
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
                            old.positions[slot[at]]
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
                let held = slot[at];
                inbox.senders[target] = sender;
                inbox.heard[target] = filled;
                if fresh[at] {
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
/// equals.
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
/// smallest value.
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
    let cell = |position: V3| {
        position.map(|coordinate| {
            let index: i32 = (coordinate / range_m).floor().as_();
            i64::from(index)
        })
    };
    let mut grid = HashMap::<_, Vec<usize>>::new();
    for (sender, &position) in positions.iter().enumerate() {
        grid.entry(cell(position)).or_default().push(sender);
    }
    let mut found = Vec::with_capacity(drones * slots);
    let mut heard = Vec::with_capacity(drones * slots);
    let mut near = Vec::new();
    for (taker, &position) in positions.iter().enumerate() {
        near.clear();
        let [x, y, z] = cell(position);
        for i in x - 1..=x + 1 {
            for j in y - 1..=y + 1 {
                for k in z - 1..=z + 1 {
                    let Some(senders) = grid.get(&[i, j, k]) else {
                        continue;
                    };
                    for &sender in senders {
                        if sender != taker {
                            let apart = norm(sub(position, positions[sender]));
                            if apart <= range_m {
                                near.push((apart, sender));
                            }
                        }
                    }
                }
            }
        }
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
    use super::{MAX_HISTORY_BYTES, Radio, Swarm, gridded};

    #[test]
    fn grid_ranks_across_corners_and_breaks_distance_ties_by_sender() {
        let positions = [
            [0.0; 3],
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [-0.25; 3],
            [0.0; 3],
            [0.75; 3],
            [10.0; 3],
        ];
        let (senders, heard) = gridded(&positions, 1.0, 5);
        assert_eq!(&senders[..5], &[4, 3, 1, 2, 0]);
        assert_eq!(&heard[..5], &[true, true, true, true, false]);
        assert_eq!(&senders[30..], &[6; 5]);
        assert_eq!(&heard[30..], &[false; 5]);
        assert_eq!(&gridded(&positions, 1.0, 3).0[..3], &[4, 3, 1]);
    }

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

    #[test]
    fn history_bytes_and_len_enforce_the_per_lane_cap_boundary() {
        let radio = Radio {
            delay_s: 0.0,
            hold_periods: 1,
            loss: 0.0,
            range_m: 10.0,
            rate_hz: 1.0,
            slots: 4,
        };
        let drones = 4;
        let per_step = radio
            .history_bytes(drones, 1)
            .expect("one history step fits inside the per-lane cap");
        let max_kept = MAX_HISTORY_BYTES / per_step;
        let max_vec_bytes = usize::try_from(isize::MAX).unwrap_or(usize::MAX);
        let below = (max_kept - 1) * per_step;
        let at_cap = max_kept * per_step;
        let above = (max_kept + 1)
            .checked_mul(per_step)
            .expect("one step past MAX_HISTORY_BYTES is representable");
        assert!(below < MAX_HISTORY_BYTES);
        assert!(at_cap <= MAX_HISTORY_BYTES);
        assert!(above > MAX_HISTORY_BYTES);
        assert!(above <= max_vec_bytes);

        assert_eq!(radio.history_bytes(drones, max_kept - 1), Ok(below));
        assert_eq!(radio.history_bytes(drones, max_kept), Ok(at_cap));
        assert_eq!(
            radio.history_bytes(drones, max_kept + 1),
            Err("Radio history exceeds allocation capacity")
        );

        let below_delay = Radio {
            delay_s: f64::from(u32::try_from(max_kept - 1).expect("fits u32")),
            ..radio
        };
        let above_delay = Radio {
            delay_s: f64::from(u32::try_from(max_kept).expect("fits u32")),
            ..radio
        };
        assert_eq!(below_delay.history_len(drones, 0, 1.0), Ok(max_kept));
        assert_eq!(
            above_delay.history_len(drones, 0, 1.0),
            Err("Radio history exceeds allocation capacity")
        );
    }

    #[test]
    fn delivery_updates_receiver_tables_in_place_without_reallocating_history() {
        let radio = Radio {
            delay_s: 1.0,
            hold_periods: 3,
            loss: 0.0,
            range_m: 5.0,
            rate_hz: 1.0,
            slots: 2,
        };
        let mut flock = Swarm {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
            velocities: vec![[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
            forces: vec![[0.0; 3]; 3],
            spins: vec![[0.0; 3]; 3],
            ..Swarm::default()
        };
        let (mut inbox, mut sent) = radio
            .opened(&flock, 0, 1.0)
            .expect("valid radio settings open history");
        let lists_ptr = inbox.lists.as_ptr();
        let row_ptrs: Vec<*const usize> = inbox.lists.iter().map(Vec::as_ptr).collect();
        let first_positions = sent[0].positions.as_ptr();

        // The broadcast from step 1 reaches drone 0 at step 2, refreshing
        // drone 1's entry while drone 2 stays in the table on hold.
        radio
            .heard(&flock, &mut inbox, [0; 2], &mut sent, 0, 1.0)
            .expect("step 0 delivery succeeds");
        assert_eq!(sent[0].positions.as_ptr(), first_positions);
        flock.positions[2] = [20.0, 0.0, 0.0];
        flock.velocities[1] = [4.0, 0.0, 0.0];
        radio
            .heard(&flock, &mut inbox, [0; 2], &mut sent, 1, 1.0)
            .expect("step 1 delivery succeeds");
        radio
            .heard(&flock, &mut inbox, [0; 2], &mut sent, 2, 1.0)
            .expect("step 2 delivery succeeds");

        assert_eq!(inbox.lists.as_ptr(), lists_ptr);
        for (slot, &ptr) in row_ptrs.iter().enumerate() {
            assert_eq!(inbox.lists[slot].as_ptr(), ptr);
        }
        assert_eq!(sent[0].positions.as_ptr(), first_positions);
        assert_eq!(sent[0].positions, flock.positions);
        assert_eq!(inbox.senders, [1, 2, 0, 2, 1, 0]);
        assert_eq!(inbox.heard, [true; 6]);
        assert_eq!(inbox.received, [2, 1, 2, 1, 1, 1]);
        assert_eq!(inbox.velocities[0], [4.0, 0.0, 0.0]);
        assert_eq!(inbox.velocities[1], [3.0, 0.0, 0.0]);
    }
}
