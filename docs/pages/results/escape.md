# The Escape From Fire

A flock can reach cooler air simply because it started farther from a fire. To ask what the [escape rule](../methods/rules.md) changes, *Thermur* launches the same drones three times from the same positions, with the same headings, wind and random draws.

<!-- escape -->

## Three Paths Through One Field

Run `thermur fly fire_sweep` to record the comparison in `fire_sweep.nc` under the run's folder in `data/runs/`. The default plan flies 1,000 drones for 120 s on four seeds. The synthetic front moves east at 1, 5 and 10 m/s in successive trials. Those speeds span the default front speed to the flock's cruise speed.

| Path | What each drone can sense |
|---|---|
| `fire` | Heat at its own position, distance to the front and the alarms its radio hears |
| `quiet` | The same wind in air at the ambient temperature, without smoke or a burning front |
| `thermal` | The heat, with the escape slot turned off |

At each saved frame the comparison reads the moving fire field at the drones' positions on all three paths. On the quiet path this answers how hot the air would have been there had the front passed through. The drones flying that path felt only the ambient air.

The table subtracts the quiet path from the fire path in `fire_quiet` and the thermal path from the fire path in `fire_thermal`, within each seed and speed. A negative difference in `hottest_k` means the hottest air anywhere along the path was cooler, in kelvin. A positive difference in `closest_m` means the nearest approach to burning ground was farther away, in meters. The closest approach stays blank when the field shows no burning ground.

## The Flock Under Alarm

A pulse starts when a drone fires after a frame in which none fired, or when the first frame already shows a firing. The table counts those starts in `firing_pulses`. A split adds one to `splits` for each extra group since the previous frame. A chain of drones within three launch spacings of one another joins a group.

For each frame with a drone alarmed or firing on the fire path, `alarm_radius_m` measures the root mean square distance from the flock's center. The table averages it over those same frames on each path. A negative difference means the flock occupied less space by this measure. With no alarm, the radius comparison stays blank.

## Heat, Spread, and Alignment

The table also holds three readings of each flight as a whole, so the `fire` path can be set against the `thermal` path whether or not an alarm spread.

| **Column** | **What It Holds** |
|---|---|
| `excess_k` | The excess over the ambient temperature at the drones' positions, averaged over every drone and saved frame, in kelvin |
| `end_radius_m` | The root mean square distance of the drones from the flock's center at the last saved frame, in meters |
| `end_polarization` | The flock's polarization averaged over the last 30 s, from 0 with headings scattered to 1 with every drone heading the same way |

In the recorded sweep the escape turn does not lower `excess_k` below the reading with the thermal response alone. The `fire` path reads 0.03 K warmer on the mean at 5 m/s and within 0.001 K of the `thermal` path at 10 m/s, and its flock ends 1.5 m and 1.7 m wider on the mean. Each of those differences is smaller than its 95% interval over the four seeds.

## How Fast the Alarm Spreads

For the first continuous pulse, *Thermur* measures each firing drone's distance from the nearest drone that fired first, using their positions at the start of the pulse. It fits that distance against the time each drone first fired. The slope in `front_speed_m_s` gives meters per second, and `front_r2` measures how closely the points follow a straight line. Fewer than three distinct firing times leave both values blank.

In the recorded sweep a straight line explains 87 to 96% of the variance at 5 m/s and 76 to 82% at 10 m/s, at mean slopes of 12.4 and 14.0 m/s, so the first pulse spreads closer to a constant speed at 5 m/s than at 10 m/s. The fire itself can set several drones off independently, so the fit alone cannot show that one drone passed its alarm to another. The default plan keeps a frame every half second, so it cannot resolve the order in which drones first seen firing together began.

## What the View Replays

The view at the top of the page replays a `fire_sweep` run. Its side view draws the `fire` and `thermal` paths of the first seed, showing 48 of the 1,000 drones, evenly spaced by index, at positions kept once a second and interpolated between. The alarmed and firing counts in its key, and the band of their share over time, read every drone of the first seed's `fire` flight at every saved frame, whereas the key's radius reads the `thermal` flight. The label at the top right gives how far the center of the `fire` flock sits ahead of the front or behind it.

The first pulse's speed and the pulse count above the band are means over the four seeds, the speed averaging only the seeds that measured one. The view opens on the slowest front that raises an alarm. At 1 m/s the front stays behind the flock for the whole flight and no drone alarms on any seed, so the first pulse's speed reads as a dash there. The three panels beneath are four-seed means too, each setting the `fire` path beside the `thermal` path, with the standard errors in the panel's tooltip.
