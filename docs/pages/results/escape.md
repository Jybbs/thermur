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

## How Fast the Alarm Spreads

For the first continuous pulse, *Thermur* measures each firing drone's distance from the nearest drone that fired first, using their positions at the start of the pulse. It fits that distance against the time each drone first fired. The slope in `front_speed_m_s` gives meters per second, and `front_r2` measures how closely the points follow a straight line. Fewer than three distinct firing times leave both values blank.

A straight line is consistent with a steady spread. The fire itself can set several drones off independently, so the fit alone cannot show that one drone passed its alarm to another. The default plan keeps a frame every half second. It misses a firing that begins and ends between frames and cannot resolve the order in which drones first seen firing together began.
