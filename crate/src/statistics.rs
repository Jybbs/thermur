//! Reads the two statistics of a flight that cost the most to compute in
//! Python, the sky visibility of `mean_sky_visibility` and the integrated
//! autocorrelation time of `Flight.autocorrelation_s`.

use num_traits::AsPrimitive;
use rayon::prelude::*;

/// Expresses a sample count in the precision of the measured values.
fn samples(count: usize) -> f64 {
    count.as_()
}

/// Computes the mean unoccluded sky fraction over `rays` across every drone
/// of `cloud`, each other drone darkening a ray by the Beer-Lambert optical
/// depth of a silhouette `radius_m` wide at peak depth `opacity_scale`.
pub fn sky_visibility(
    cloud: &[[f64; 3]],
    opacity_scale: f64,
    radius_m: f64,
    rays: &[[f64; 3]],
) -> f64 {
    if cloud.is_empty() {
        return 1.0;
    }
    let visible: f64 = cloud
        .par_iter()
        .enumerate()
        .map(|(observer, here)| {
            let mut depths = vec![0.0; rays.len()];
            for (other, there) in cloud.iter().enumerate() {
                if other == observer {
                    continue;
                }
                let offset: [f64; 3] = std::array::from_fn(|axis| there[axis] - here[axis]);
                let distance = offset.iter().map(|part| part * part).sum::<f64>().sqrt();
                if distance <= 0.0 {
                    continue;
                }
                let bearing = offset.map(|part| part / distance);
                let hyp = distance.hypot(radius_m);
                let cap = (radius_m * radius_m / (hyp * (hyp + distance))).max(1e-12);
                for (depth, ray) in depths.iter_mut().zip(rays) {
                    let cosine = bearing[0] * ray[0] + bearing[1] * ray[1] + bearing[2] * ray[2];
                    let separation = (1.0 - cosine).max(0.0);
                    // exp(-746) rounds to zero even with subnormal f64 values.
                    if separation <= 746.0 * cap {
                        *depth += (-separation / cap).exp();
                    }
                }
            }
            depths
                .iter()
                .map(|depth| (-opacity_scale * depth).exp())
                .sum::<f64>()
        })
        .sum();
    visible / samples(cloud.len() * rays.len())
}

/// Computes the normalized autocorrelation of `series` at every lag, as
/// emcee's `function_1d` does through its zero-padded transform.
fn autocorrelated(series: &[f64]) -> Vec<f64> {
    let mean = series.iter().sum::<f64>() / samples(series.len());
    let centered: Vec<f64> = series.iter().map(|value| value - mean).collect();
    let mut curve: Vec<f64> = (0..centered.len())
        .map(|lag| {
            centered[lag..]
                .iter()
                .zip(&centered)
                .map(|(a, b)| a * b)
                .sum()
        })
        .collect();
    let zero = curve[0];
    for value in &mut curve {
        *value /= zero;
    }
    curve
}

/// Reads the integrated time of a normalized autocorrelation `curve` taken
/// every `step`, as `integrated` does through emcee's `auto_window` at a
/// window of five.
pub fn integrated(curve: &[f64], step: f64) -> f64 {
    let mut total = 0.0;
    let times: Vec<f64> = curve
        .iter()
        .map(|value| {
            total += value;
            2.0 * total - 1.0
        })
        .collect();
    let window = times
        .iter()
        .enumerate()
        .position(|(lag, &time)| samples(lag) >= 5.0 * time)
        .filter(|&lag| lag > 0)
        .unwrap_or(times.len() - 1);
    times[window] * step
}

/// Reads the integrated autocorrelation time of each drone's heading
/// relative to the flock's, averaging the autocorrelation over each
/// component of each drone's heading before integrating it, in seconds.
///
/// `headings` holds one frame after another, each `drones` rows of three.
pub fn autocorrelation_s(headings: &[[f64; 3]], drones: usize, step: f64) -> f64 {
    let frames = headings.len() / drones;
    let relative: Vec<[f64; 3]> = headings
        .chunks(drones)
        .flat_map(|frame| {
            let mean: [f64; 3] = std::array::from_fn(|axis| {
                frame.iter().map(|row| row[axis]).sum::<f64>() / samples(drones)
            });
            frame
                .iter()
                .map(move |row| std::array::from_fn(|axis| row[axis] - mean[axis]))
        })
        .collect();
    let curves: Vec<Vec<f64>> = (0..drones * 3)
        .into_par_iter()
        .map(|column| {
            let series: Vec<f64> = (0..frames)
                .map(|frame| relative[frame * drones + column / 3][column % 3])
                .collect();
            autocorrelated(&series)
        })
        .collect();
    let curve: Vec<f64> = (0..frames)
        .map(|lag| curves.iter().map(|curve| curve[lag]).sum::<f64>() / samples(curves.len()))
        .collect();
    integrated(&curve, step)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distant_silhouettes_still_cover_aligned_rays() {
        assert_eq!((-746.0_f64).exp(), 0.0);
        let cloud = [[0.0; 3], [1_000.0, 0.0, 0.0]];
        let rays = [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]];
        let visible = sky_visibility(&cloud, 3.0, 0.34, &rays);
        assert!((visible - f64::midpoint(1.0, (-3.0_f64).exp())).abs() < f64::EPSILON);
    }

    #[test]
    fn integrated_reads_the_last_lag_where_no_window_closes() {
        assert_eq!(integrated(&[1.0, 1.0, 1.0], 0.5), 2.5);
    }

    #[test]
    fn integrated_stops_at_the_first_closing_lag() {
        assert_eq!(integrated(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 1.0), 1.0);
    }
}
