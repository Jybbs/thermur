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

For each score, the mean gives equal weight to each fire. The standard deviation measures the spread of the six fire means. The standard error measures variation across seeds, using each seed's mean over the same six fires. A seed missing a score on any fire drops out of that score on every fire. The standard error needs at least two seeds with readings on all six fires.

<!-- held-out -->

No measurements across all six windows are recorded here.

<!-- /held-out -->

Run `thermur fly held_out_statistics held_out_spread` to record the scores by fire and seed and their spread. Run `mise measure` with that run's folder under `data/runs/`, then `mise render`, to write the results here.
