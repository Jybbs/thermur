//! Cached-descent virtual Brownian tree matching `diffrax.VirtualBrownianTree`
//! with `BrownianIncrement` and `spline="sqrt"`.

use crate::key::{fill_normals, split_array};

#[derive(Clone)]
struct Node {
    path: u32,
    s: f32,
    key: [u32; 2],
    w_s: Vec<f32>,
    w_su: Vec<f32>,
}

/// One leaf of a virtual Brownian tree, caching the active root-to-leaf path
/// and the last evaluated point so consecutive steps reuse shared ancestors
/// without altering any floating-point result.
pub(crate) struct BrownianTree {
    depth: u32,
    t0: f32,
    t1: f32,
    inv_span: f32,
    scale: f32,
    size: usize,
    nodes: Vec<Node>,
    draw: Vec<f32>,
    leaf: Vec<f32>,
    leaf_path: u32,
    low: Vec<f32>,
    last_r_bits: Option<u32>,
    last_w: Vec<f32>,
}

/// The deepest level a tree descends to, a deeper path overflowing `u32` or
/// equaling the `u32::MAX` that marks a node holding no path.
const DEEPEST: u32 = 31;

fn pow2_neg(level: u32) -> f32 {
    f32::from_bits((127_u32 - level) << 23)
}

fn exact_f32(value: u32) -> f32 {
    let hi = u16::try_from(value >> 16).expect("high 16 bits fit in u16");
    let lo = u16::try_from(value & 0xFFFF).expect("low 16 bits fit in u16");
    f32::from(hi) * 65_536.0_f32 + f32::from(lo)
}

impl BrownianTree {
    /// Creates a tree over `[t0, t1]` at resolution `tol` for `size` floats.
    ///
    /// Returns an error naming the argument at fault unless `t0` is below
    /// `t1` and `tol` is positive and reached within `DEEPEST` halvings of
    /// the interval, the most a `u32` path holds beside its unset marker.
    pub(crate) fn new(
        leaf_key: [u32; 2],
        size: usize,
        t0: f32,
        t1: f32,
        tol: f32,
    ) -> Result<Self, &'static str> {
        if ![t0, t1].is_sorted_by(|low, high| low < high) {
            return Err("t0 must be strictly less than t1");
        }
        let span = t1 - t0;
        let scaled_tol = tol / span;
        let depth = (0..=DEEPEST)
            .find(|&level| pow2_neg(level) <= scaled_tol)
            .ok_or("tol must be positive and at least 2^-31 of the interval")?;
        let [state_key, init_key] = split_array::<2>(leaf_key);
        let mut nodes: Vec<Node> = (0..=depth)
            .map(|_| Node {
                path: u32::MAX,
                s: 0.0_f32,
                key: [0, 0],
                w_s: vec![0.0_f32; size],
                w_su: vec![0.0_f32; size],
            })
            .collect();
        nodes[0].path = 0;
        nodes[0].key = state_key;
        fill_normals(init_key, &mut nodes[0].w_su);

        Ok(Self {
            depth,
            t0,
            t1,
            inv_span: 1.0_f32 / span,
            scale: span.sqrt(),
            size,
            nodes,
            draw: vec![0.0_f32; size],
            leaf: vec![0.0_f32; size],
            leaf_path: u32::MAX,
            low: vec![0.0_f32; size],
            last_r_bits: None,
            last_w: vec![0.0_f32; size],
        })
    }

    /// Evaluates the normalized path `W(r)` for `r` in `[0, 1]` into `out`.
    pub(crate) fn eval_normalized(&mut self, r: f32, out: &mut [f32]) {
        let r_bits = r.to_bits();
        if self.last_r_bits == Some(r_bits) {
            out.copy_from_slice(&self.last_w);
            return;
        }

        let mut path = 0_u32;
        for level in 0..self.depth {
            let level_idx = level as usize;
            let (head, tail) = self.nodes.split_at_mut(level_idx + 1);
            let parent = &head[level_idx];
            let child = &mut tail[0];
            let su = pow2_neg(level);
            let t = parent.s + su * 0.5_f32;
            let right = r > t;
            path = (path << 1) | u32::from(right);
            if child.path == path {
                continue;
            }
            let [key_st, midpoint_key, key_tu] = split_array::<3>(parent.key);
            fill_normals(midpoint_key, &mut self.draw);
            let half_root = su.sqrt() * 0.5_f32;
            for i in 0..self.size {
                let mean = 0.5_f32 * parent.w_su[i];
                let term = half_root * self.draw[i];
                let w_st = mean + term;
                let w_tu = mean - term;
                if right {
                    child.w_s[i] = parent.w_s[i] + w_st;
                    child.w_su[i] = w_tu;
                } else {
                    child.w_s[i] = parent.w_s[i];
                    child.w_su[i] = w_st;
                }
            }
            child.s = if right { t } else { parent.s };
            child.key = if right { key_st } else { key_tu };
            child.path = path;
        }

        let node = &self.nodes[self.depth as usize];
        if self.leaf_path != path {
            fill_normals(node.key, &mut self.leaf);
            self.leaf_path = path;
        }
        let su = pow2_neg(self.depth);
        let sr = (r - node.s).max(0.0_f32);
        let ru = (su - sr).max(0.0_f32);
        let share = sr / su;
        let bridge = (sr * ru / su).sqrt();
        for i in 0..self.size {
            let w_mean = share.mul_add(node.w_su[i], node.w_s[i]);
            out[i] = bridge.mul_add(self.leaf[i], w_mean);
        }

        self.last_r_bits = Some(r_bits);
        self.last_w.copy_from_slice(out);
    }

    /// Computes the increment over `[start, end]` into `out`, returning an
    /// error where either time lies outside the tree's `[t0, t1]`.
    pub(crate) fn increment_into(
        &mut self,
        start: f32,
        end: f32,
        out: &mut [f32],
    ) -> Result<(), &'static str> {
        if [start, end]
            .iter()
            .any(|&time| ![self.t0, time, self.t1].is_sorted())
        {
            return Err("Cannot evaluate BrownianTree outside of its range [t0, t1].");
        }
        let r0 = (start - self.t0) * self.inv_span;
        let r1 = (end - self.t0) * self.inv_span;
        let mut low = std::mem::take(&mut self.low);
        self.eval_normalized(r0, &mut low);
        self.eval_normalized(r1, out);
        for (value, &start_val) in out.iter_mut().zip(&low) {
            *value = self.scale * (*value - start_val);
        }
        self.low = low;
        Ok(())
    }

    /// Computes the increment over `[start, end]`, returning an error where
    /// either time lies outside the tree's `[t0, t1]`.
    pub(crate) fn increment(&mut self, start: f32, end: f32) -> Result<Vec<f32>, &'static str> {
        let mut out = vec![0.0_f32; self.size];
        self.increment_into(start, end, &mut out)?;
        Ok(out)
    }

    /// Computes `count` consecutive increments of `step_s` each, step `first`
    /// starting `first` steps after the tree's `t0`, returning an error where
    /// a step leaves the tree's `[t0, t1]`.
    pub(crate) fn step_increments(
        &mut self,
        step_s: f32,
        first: u32,
        count: u32,
    ) -> Result<Vec<f32>, &'static str> {
        let mut out = vec![0.0_f32; count as usize * self.size];
        for (offset, row) in (0..count).zip(out.chunks_mut(self.size.max(1))) {
            let step_f = exact_f32(first + offset);
            let start = self.t0 + step_f * step_s;
            let end = self.t0 + step_f.mul_add(step_s, step_s);
            self.increment_into(start, end, row)?;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::BrownianTree;

    #[test]
    fn new_rejects_an_empty_interval_and_an_unreachable_tol() {
        for (t0, t1) in [(1.0_f32, 1.0_f32), (2.0, 1.0), (f32::NAN, 1.0)] {
            assert!(BrownianTree::new([0, 1], 1, t0, t1, 0.25).is_err());
        }
        for tol in [0.0_f32, -0.25, f32::NAN, f32::from_bits(95 << 23)] {
            assert!(BrownianTree::new([0, 1], 1, 0.0, 1.0, tol).is_err());
        }
        assert!(BrownianTree::new([0, 1], 1, 0.0, 1.0, f32::from_bits(96 << 23)).is_ok());
    }

    #[test]
    fn increment_rejects_a_time_outside_the_interval() {
        let mut tree = BrownianTree::new([0, 1], 2, 10.0, 11.0, 0.25).expect("valid tree");
        for (start, end) in [(9.5_f32, 10.5_f32), (10.5, 11.5), (f32::NAN, 10.5)] {
            assert!(tree.increment(start, end).is_err());
        }
        assert!(tree.increment(10.0, 11.0).is_ok());
        assert!(tree.step_increments(0.25, 3, 2).is_err());
    }

    #[test]
    fn step_increments_start_at_the_trees_t0() {
        let mut stepped = BrownianTree::new([0, 1], 2, 10.0, 11.0, 0.25).expect("valid tree");
        let mut direct = BrownianTree::new([0, 1], 2, 10.0, 11.0, 0.25).expect("valid tree");
        let want = [
            direct.increment(10.0, 10.25).expect("first step in range"),
            direct.increment(10.25, 10.5).expect("second step in range"),
        ]
        .concat();
        assert_eq!(stepped.step_increments(0.25, 0, 2), Ok(want));
    }
}
