//! Reads Brownian increments off the path diffrax's `VirtualBrownianTree`
//! draws with its default `sqrt` spline and no Lévy area, from the same keys
//! and in the same single-precision steps, so one seed gives one path.

use crate::random::{normal, split, Key};

/// One interval of the tree's bisection, with the path at its two ends and
/// the key its own midpoint and children derive from.
#[derive(Clone)]
struct Interval {
    key: Key,
    s: f32,
    w_s: Vec<f32>,
    w_su: Vec<f32>,
    w_u: Vec<f32>,
}

/// The tree over one array of the state, holding the intervals its last
/// query descended through, which the next query reuses while it descends
/// the same way.
struct Leaf {
    descent: Vec<(bool, Interval)>,
    root: Interval,
    size: usize,
}

impl Leaf {
    fn new(key: Key, size: usize) -> Self {
        let initial = split(key, 1);
        let w_1: Vec<f32> = (0..size as u64).map(|index| normal(initial, index)).collect();
        Self {
            descent: Vec::new(),
            root: Interval {
                key: split(key, 0),
                s: 0.0,
                w_s: vec![0.0; size],
                w_su: w_1.clone(),
                w_u: w_1,
            },
            size,
        }
    }

    /// Reads the path at `r`, a share of the tree's span, descending until
    /// the interval is no wider than `tolerance` and then bridging inside it.
    fn at(&mut self, r: f32, tolerance: f32) -> Vec<f32> {
        let mut level = 0usize;
        loop {
            let width = 2f32.powi(-(level as i32));
            if width <= tolerance {
                break;
            }
            let parent = if level == 0 { &self.root } else { &self.descent[level - 1].1 };
            let midpoint = parent.s + width / 2.0;
            let right = r > midpoint;
            if self.descent.get(level).is_none_or(|(went, _)| *went != right) {
                let child = bisected(parent, width, right, midpoint, self.size);
                self.descent.truncate(level);
                self.descent.push((right, child));
            }
            level += 1;
        }
        let last = if level == 0 { &self.root } else { &self.descent[level - 1].1 };
        let su = 2f32.powi(-(level as i32));
        let sr = (r - last.s).max(0.0);
        let ru = (su - sr).max(0.0);
        let spread = (sr * ru / su).sqrt();
        (0..self.size)
            .map(|index| {
                last.w_s[index] + sr / su * last.w_su[index]
                    + spread * normal(last.key, index as u64)
            })
            .collect()
    }
}

/// Bisects `parent`, `width` wide, at `midpoint`, keeping the right half
/// where `right` holds, its key being the left half's as diffrax keeps it.
fn bisected(parent: &Interval, width: f32, right: bool, midpoint: f32, size: usize) -> Interval {
    let middle = split(parent.key, 1);
    let half = width.sqrt() / 2.0;
    let mut child = Interval {
        key: if right { split(parent.key, 0) } else { split(parent.key, 2) },
        s: if right { midpoint } else { parent.s },
        w_s: Vec::with_capacity(size),
        w_su: Vec::with_capacity(size),
        w_u: Vec::with_capacity(size),
    };
    for index in 0..size {
        let mean = 0.5 * parent.w_su[index];
        let bridge = half * normal(middle, index as u64);
        let w_st = mean + bridge;
        let w_tu = mean - bridge;
        let w_t = parent.w_s[index] + w_st;
        if right {
            child.w_s.push(w_t);
            child.w_u.push(parent.w_u[index]);
            child.w_su.push(w_tu);
        } else {
            child.w_s.push(parent.w_s[index]);
            child.w_u.push(w_t);
            child.w_su.push(w_st);
        }
    }
    child
}

/// The Brownian path over `[0, span]`, one tree per array of the state
/// that takes noise.
pub struct Path {
    leaves: Vec<Leaf>,
    last: Option<(u32, Vec<Vec<f32>>)>,
    span: f32,
    tolerance: f32,
}

impl Path {
    /// Builds the path diffrax builds from `key` over a state of arrays
    /// each `size` numbers long, keeping only the arrays `taken` lists by
    /// their place in the state, each array's key being the split of `key`
    /// at that place.
    pub fn new(key: Key, taken: &[u32], size: usize, span: f32, resolution: f32) -> Self {
        Self {
            leaves: taken.iter().map(|&place| Leaf::new(split(key, place), size)).collect(),
            last: None,
            span,
            tolerance: resolution / span,
        }
    }

    fn at(&mut self, t: f32) -> Vec<Vec<f32>> {
        if let Some((bits, values)) = &self.last
            && *bits == t.to_bits()
        {
            return values.clone();
        }
        let r = t / self.span;
        let values: Vec<Vec<f32>> =
            self.leaves.iter_mut().map(|leaf| leaf.at(r, self.tolerance)).collect();
        self.last = Some((t.to_bits(), values.clone()));
        values
    }

    /// Reads the increment of each kept array between `t0` and `t1`.
    pub fn increment(&mut self, t0: f32, t1: f32) -> Vec<Vec<f32>> {
        let start = self.at(t0);
        let end = self.at(t1);
        let root = self.span.sqrt();
        start
            .iter()
            .zip(&end)
            .map(|(before, after)| {
                before.iter().zip(after).map(|(b, a)| root * (a - b)).collect()
            })
            .collect()
    }
}
