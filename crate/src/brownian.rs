//! Cached-descent virtual Brownian tree matching `diffrax.VirtualBrownianTree`
//! with `BrownianIncrement` and `spline="sqrt"`.

use num_traits::AsPrimitive;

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
    t0: f64,
    span: f32,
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

impl BrownianTree {
    /// Creates a tree over `[t0, t1]` at resolution `tol` for `size` floats.
    ///
    /// Requires an increasing interval whose length and reciprocal fit in
    /// `f32`, and a positive `tol` reached within `DEEPEST` halvings.
    pub(crate) fn new(
        leaf_key: [u32; 2],
        size: usize,
        t0: f64,
        t1: f64,
        tol: f64,
    ) -> Result<Self, &'static str> {
        if ![t0, t1].is_sorted_by(|low, high| low < high) {
            return Err("t0 must be strictly less than t1");
        }
        // Diffrax normalizes Python scalars before JAX rounds to the leaf dtype.
        let span = t1 - t0;
        let scaled_tol: f32 = (tol / span).as_();
        let path_span: f32 = span.as_();
        let inv_span = path_span.recip();
        if !path_span.is_finite() || !inv_span.is_finite() {
            return Err("the interval and its reciprocal must be finite in float32");
        }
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
            span: path_span,
            inv_span,
            scale: path_span.sqrt(),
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

    /// Tests a pair of normalized times against `[0, 1]` in the precision of
    /// the path, as Diffrax tests them after rescaling.
    fn check_normalized(start: f32, end: f32) -> Result<(), &'static str> {
        let range = 0.0_f32..=1.0;
        if !range.contains(&start) || !range.contains(&end) {
            return Err("Cannot evaluate BrownianTree outside of its range [t0, t1].");
        }
        Ok(())
    }

    /// Normalizes an absolute time as Diffrax rescales a Python scalar,
    /// rounding its float64 offset from `t0` to float32 before dividing by
    /// the span.
    fn normalized(&self, time: f64) -> f32 {
        let offset: f32 = (time - self.t0).as_();
        offset / self.span
    }

    /// Evaluates a validated pair of normalized times in the leaf's precision.
    fn increment_normalized(&mut self, start: f32, end: f32, out: &mut [f32]) {
        let mut low = std::mem::take(&mut self.low);
        self.eval_normalized(start, &mut low);
        self.eval_normalized(end, out);
        for (value, &start_val) in out.iter_mut().zip(&low) {
            *value = self.scale * (*value - start_val);
        }
        self.low = low;
    }

    /// Computes the increment over `[start, end]`, returning an error where
    /// either time lies outside the tree's `[t0, t1]`.
    pub(crate) fn increment(&mut self, start: f64, end: f64) -> Result<Vec<f32>, &'static str> {
        let (start, end) = (self.normalized(start), self.normalized(end));
        Self::check_normalized(start, end)?;
        let mut out = vec![0.0_f32; self.size];
        self.increment_normalized(start, end, &mut out);
        Ok(out)
    }

    /// Computes the increments of `count` consecutive steps from step `first`,
    /// `times` giving the normalized start and end of a step, returning an
    /// error where a step leaves `[0, 1]` or its index exceeds `u32::MAX`.
    fn batch(
        &mut self,
        first: u32,
        count: u32,
        times: impl Fn(&Self, u32) -> (f32, f32),
    ) -> Result<Vec<f32>, &'static str> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let last = first
            .checked_add(count - 1)
            .ok_or("step index exceeds u32")?;
        // Equal steps are monotone, so the last step bounds the whole batch.
        let (start, end) = times(self, last);
        Self::check_normalized(start, end)?;
        if self.size == 0 {
            return Ok(Vec::new());
        }

        let mut out = vec![0.0_f32; count as usize * self.size];
        for (step, row) in (first..=last).zip(out.chunks_exact_mut(self.size)) {
            let (start, end) = times(self, step);
            self.increment_normalized(start, end, row);
        }
        Ok(out)
    }

    /// Computes `count` consecutive increments of `step_s` each, step `index`
    /// running between the absolute times `t0 + index * step_s` and `t0 +
    /// (index + 1) * step_s` as `increment` evaluates them, returning an error
    /// where a step leaves the tree's `[t0, t1]` or its index exceeds `u32::MAX`.
    pub(crate) fn step_increments(
        &mut self,
        step_s: f64,
        first: u32,
        count: u32,
    ) -> Result<Vec<f32>, &'static str> {
        self.batch(first, count, |tree, step| {
            let at = |index: f64| tree.normalized(tree.t0 + index * step_s);
            (at(f64::from(step)), at(f64::from(step) + 1.0))
        })
    }

    /// Computes `count` consecutive increments of `step_s` each in the float32
    /// arithmetic of the compiled flight, whose step `index` runs from `index *
    /// step_s` to `index * step_s + step_s`, returning an error where `t0` is not
    /// zero, a step leaves the tree's `[t0, t1]`, or its index exceeds `u32::MAX`.
    pub(crate) fn flight_increments(
        &mut self,
        step_s: f64,
        first: u32,
        count: u32,
    ) -> Result<Vec<f32>, &'static str> {
        if self.t0 != 0.0 {
            return Err("flight steps are counted from a t0 of zero");
        }
        let dt: f32 = step_s.as_();
        self.batch(first, count, |tree, step| {
            let step: f32 = step.as_();
            // The compiled flight fuses `step * dt + dt` before the reciprocal multiply.
            (
                step * dt * tree.inv_span,
                step.mul_add(dt, dt) * tree.inv_span,
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::BrownianTree;

    #[test]
    fn new_rejects_an_empty_interval_and_an_unreachable_tol() {
        for (t0, t1) in [(1.0_f64, 1.0_f64), (2.0, 1.0), (f64::NAN, 1.0)] {
            assert!(BrownianTree::new([0, 1], 1, t0, t1, 0.25).is_err());
        }
        for tol in [0.0_f64, -0.25, f64::NAN, 2.0_f64.powi(-32)] {
            assert!(BrownianTree::new([0, 1], 1, 0.0, 1.0, tol).is_err());
        }
        assert!(BrownianTree::new([0, 1], 1, 0.0, 1.0, 2.0_f64.powi(-31)).is_ok());
    }

    #[test]
    fn new_rejects_unrepresentable_spans() {
        for span in [f64::MIN_POSITIVE, f64::MAX] {
            assert!(BrownianTree::new([0, 1], 1, 0.0, span, span).is_err());
        }
    }

    #[test]
    fn increment_rejects_a_time_outside_the_interval() {
        let mut tree = BrownianTree::new([0, 1], 2, 10.0, 11.0, 0.25).expect("valid tree");
        for (start, end) in [(9.5_f64, 10.5_f64), (10.5, 11.5), (f64::NAN, 10.5)] {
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

    #[test]
    fn step_increments_check_the_last_index_before_evaluating() {
        let mut tree = BrownianTree::new([0, 1], 2, 0.0, 1.0, 0.25).expect("valid tree");
        let step = 2.0_f64.powi(-32);
        assert!(tree.step_increments(step, u32::MAX, 2).is_err());
        assert!(tree.last_r_bits.is_none());
        assert!(tree.step_increments(step, u32::MAX, 1).is_ok());
    }

    #[test]
    fn step_increments_reach_an_endpoint_a_far_origin_rounds() {
        let (t0, t1) = (1e8_f64, 1e8_f64 + 0.1);
        let mut stepped = BrownianTree::new([0, 1], 2, t0, t1, 0.005).expect("valid tree");
        let mut direct = BrownianTree::new([0, 1], 2, t0, t1, 0.005).expect("valid tree");
        let want = direct.increment(t0 + 4.0 * 0.02, t1);
        assert!(want.is_ok());
        assert_eq!(stepped.step_increments(0.02, 4, 1), want);
        assert!(stepped.step_increments(0.02, 4, 2).is_err());
    }

    #[test]
    fn flight_increments_count_from_zero_and_stay_inside_the_tree() {
        let mut shifted = BrownianTree::new([0, 1], 2, 10.0, 11.0, 0.25).expect("valid tree");
        assert!(shifted.flight_increments(0.25, 0, 1).is_err());
        let mut tree = BrownianTree::new([0, 1], 2, 0.0, 1.0, 0.25).expect("valid tree");
        assert!(tree.flight_increments(0.25, 3, 2).is_err());
        assert!(tree.last_r_bits.is_none());
        assert_eq!(
            tree.flight_increments(0.25, 0, 4).map(|out| out.len()),
            Ok(8)
        );
    }
}
