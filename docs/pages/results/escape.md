# The Escape From Fire

The [six held-out fires](../data/index.md#the-held-out-fires) played no part in choosing the flock's settings. The launch and the roost share a center where the head of each fire arrives halfway through the flight. The parametric threat and the sample stay out of these results.

## Paired Flights

The flock flies twice from the same launch with the same wind and random draws. On the `fire` path the drones receive the plume's temperature, smoke, and distance to burning ground. On the `quiet` path they fly in ambient air without smoke or burning ground. Both paths are scored in the original plume. The `fire_quiet` difference subtracts the quiet reading from the fire reading within each seed.

The default [interaction rules](../methods/rules.md) respond to wind alone among those air readings. The paired flights therefore give a baseline for exposure. The flock has no alarm state, so these flights cannot measure escape events, compaction under alarm, or the speed of an alarm wave. A comparison with a flock that responds to heat alone also requires a thermal response.

Only readings inside the grid count toward heat, wind, and distance to the front. The `above_share` score gives the share of drone-time above the grid. Each drone's dose sums its excess temperature over time in kelvin-seconds, and its `hot_s` counts the seconds it flies above 50 °C. The median, 90th percentile, and maximum describe both across drones within each seed. A drone that never enters the grid has neither. The recorded table also holds each drone's own dose and seconds.

| **Score** | **Reading** |
|---|---|
| `excess_k`, `hottest_k` | Mean temperature above ambient and highest air temperature, both in kelvin |
| `closest_m` | Shortest horizontal distance to burning ground, in meters |
| `hot_share`, `rising_share` | Share of observed drones ever above 50 °C and share of observed drone-time in air rising faster than the drone can descend |
| `giant_fraction`, `splits` | Share of the flock in the largest group at the end and total increases in group count between consecutive frames |
| `end_radius_m` | Root mean square distance from the flock's center at the last frame, in meters |
| `polarization`, `end_polarization` | Mean alignment over the settled frames and over the last 30 s |

## Held-Out Results

The `fire` and `quiet` flights score the same on every fire and seed, since the rules read nothing from the air but the wind, so each `fire_quiet` row is zero. The other rows therefore measure what the flock is exposed to rather than how it responds. Only one of the six fires, `wrfout_W5F13R4`, puts any drone above 50 °C, which is why the standard deviation across fires exceeds the mean for `hot_share`, `hot_p90_s`, and `hot_max_s`.

For each score, the mean gives equal weight to each fire. The standard deviation measures the spread of the six fire means. The standard error measures variation across seeds, using each seed's mean over the same six fires. A seed missing a score on any fire drops out of that score on every fire. The standard error needs at least two seeds with readings on all six fires.

`thermur fetch held-out` fetches the six windows, and `thermur fly held_out_statistics held_out_spread` records the scores by fire and seed and their spread under `data/runs/`. Running `mise measure` with that run's folder and then `mise render` writes the table below from it.

<!-- held-out -->

Each flight used 1,000 drones for 120 s over 4 seeds drawn from seed `0`.

| **Statistic** | **Path** | **Mean** | **SD Across Fires** | **SE Across Seeds** |
|---|---|---|---|---|
| `giant_fraction` | `fire` | 0.7521 | 0.1968 | 0.0031 |
| `giant_fraction` | `quiet` | 0.7521 | 0.1968 | 0.0031 |
| `giant_fraction` | `fire_quiet` | 0.0 | 0.0 | 0.0 |
| `polarization` | `fire` | 0.871 | 0.0921 | 0.0036 |
| `polarization` | `quiet` | 0.871 | 0.0921 | 0.0036 |
| `polarization` | `fire_quiet` | 0.0 | 0.0 | 0.0 |
| `above_share` | `fire` | 0.056 | 0.1096 | 0.0012 |
| `above_share` | `quiet` | 0.056 | 0.1096 | 0.0012 |
| `above_share` | `fire_quiet` | 0.0 | 0.0 | 0.0 |
| `closest_m` | `fire` | 0.0 | 0.0 | 0.0 |
| `closest_m` | `quiet` | 0.0 | 0.0 | 0.0 |
| `closest_m` | `fire_quiet` | 0.0 | 0.0 | 0.0 |
| `dose_median_k_s` | `fire` | 177.439 | 205.6815 | 2.2871 |
| `dose_median_k_s` | `quiet` | 177.439 | 205.6815 | 2.2871 |
| `dose_median_k_s` | `fire_quiet` | 0.0 | 0.0 | 0.0 |
| `dose_p90_k_s` | `fire` | 453.3615 | 265.8428 | 5.9329 |
| `dose_p90_k_s` | `quiet` | 453.3615 | 265.8428 | 5.9329 |
| `dose_p90_k_s` | `fire_quiet` | 0.0 | 0.0 | 0.0 |
| `dose_max_k_s` | `fire` | 1440.5186 | 1121.3645 | 87.802 |
| `dose_max_k_s` | `quiet` | 1440.5186 | 1121.3645 | 87.802 |
| `dose_max_k_s` | `fire_quiet` | 0.0 | 0.0 | 0.0 |
| `end_polarization` | `fire` | 0.7806 | 0.1178 | 0.0086 |
| `end_polarization` | `quiet` | 0.7806 | 0.1178 | 0.0086 |
| `end_polarization` | `fire_quiet` | 0.0 | 0.0 | 0.0 |
| `end_radius_m` | `fire` | 428.3418 | 164.5239 | 5.7633 |
| `end_radius_m` | `quiet` | 428.3418 | 164.5239 | 5.7633 |
| `end_radius_m` | `fire_quiet` | 0.0 | 0.0 | 0.0 |
| `excess_k` | `fire` | 2.1822 | 2.4412 | 0.0165 |
| `excess_k` | `quiet` | 2.1822 | 2.4412 | 0.0165 |
| `excess_k` | `fire_quiet` | 0.0 | 0.0 | 0.0 |
| `hot_median_s` | `fire` | 0.0 | 0.0 | 0.0 |
| `hot_median_s` | `quiet` | 0.0 | 0.0 | 0.0 |
| `hot_median_s` | `fire_quiet` | 0.0 | 0.0 | 0.0 |
| `hot_p90_s` | `fire` | 0.6875 | 1.684 | 0.0208 |
| `hot_p90_s` | `quiet` | 0.6875 | 1.684 | 0.0208 |
| `hot_p90_s` | `fire_quiet` | 0.0 | 0.0 | 0.0 |
| `hot_max_s` | `fire` | 10.4375 | 25.5665 | 2.0328 |
| `hot_max_s` | `quiet` | 10.4375 | 25.5665 | 2.0328 |
| `hot_max_s` | `fire_quiet` | 0.0 | 0.0 | 0.0 |
| `hot_share` | `fire` | 0.0391 | 0.0958 | 0.0008 |
| `hot_share` | `quiet` | 0.0391 | 0.0958 | 0.0008 |
| `hot_share` | `fire_quiet` | 0.0 | 0.0 | 0.0 |
| `hottest_k` | `fire` | 321.8144 | 19.012 | 0.7467 |
| `hottest_k` | `quiet` | 321.8144 | 19.012 | 0.7467 |
| `hottest_k` | `fire_quiet` | 0.0 | 0.0 | 0.0 |
| `rising_share` | `fire` | 0.1152 | 0.1096 | 0.0017 |
| `rising_share` | `quiet` | 0.1152 | 0.1096 | 0.0017 |
| `rising_share` | `fire_quiet` | 0.0 | 0.0 | 0.0 |
| `splits` | `fire` | 95.1667 | 43.3479 | 2.6606 |
| `splits` | `quiet` | 95.1667 | 43.3479 | 2.6606 |
| `splits` | `fire_quiet` | 0.0 | 0.0 | 0.0 |

<!-- /held-out -->
