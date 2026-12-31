# The Escape From Fire

A flock can reach cooler air simply because it started farther from a fire. To ask what a fire changes, *Thermur* launches the same drones three times from the same positions, with the same headings, wind, and random draws.

The [escape rule](../methods/rules.md#the-escape) can turn each drone, in every alarm state, toward lower alertness. The drone fits a plane to the alertness reports its radio has received and turns horizontally at its own alertness times $`\pi`$ radians per `firing_s`. A flat plane, fewer than three reports, or neighbors lying on a single line give it no turn. The turn is off by default, and it stays off until a sweep favors it, so under the defaults the alarm passes from drone to drone while no command changes.

## Three Flight Paths

Run `thermur fly fire_sweep --escape.turning` to record the comparison with the turn on, in `fire_sweep.nc` under the run's folder in `data/runs/`. Without the flag, the `fire` path flies the same motion as the `thermal` path, so the table then sets the fire only against the quiet air. The default plan flies 1,000 drones for 120 s on four seeds. The synthetic front moves east at 1, 5, and 10 m/s in successive trials. Those speeds span the default front speed to the flock's cruise speed.

| **Path** | **What Each Drone Can Sense** |
|---|---|
| `fire` | Heat at its own position, distance to the front, and the alarms its radio hears |
| `quiet` | The same wind in air at the ambient temperature, without smoke or a burning front |
| `thermal` | The heat, with the escape slot left empty |

At each saved frame, the comparison reads the moving fire field at the drones' positions on all three paths. On the quiet path, this answers how hot the air would have been there had the front passed through. The drones flying that path felt only the ambient air.

On all three paths, the [pull toward the roost](../methods/rules.md#the-roost) weakens as a drone stores heat. The strain depends on the air temperature itself, so even the quiet flight can build strain when the ambient air exceeds `unstrained_k`. The thermal and escape rules respond to separate cues, the excess over ambient and the distance to burning ground.

At each height the median air temperature across the grid supplies the ambient temperature. If you crop the grid, keep the first of its middle columns at least five times `edge_m` ahead of the front at the last snapshot you keep. The sweep rejects a narrower margin because heat from the fire could otherwise reach the quiet path.

The table subtracts the quiet path from the fire path in `fire_quiet` and the thermal path from the fire path in `fire_thermal`, within each seed and speed. A negative difference in `hottest_k` means the hottest air anywhere along the path was cooler, in kelvin. A positive difference in `closest_m` means the nearest approach to burning ground was farther away, in meters. The closest approach stays blank when the field shows no burning ground.

## The Flock Under Alarm

A pulse starts when a drone fires after a frame in which none fired, or when the first frame already shows a firing. The table counts those starts in `firing_pulses`. A split adds one to `splits` for each extra group since the previous frame. A chain of drones within three launch spacings of one another joins a group.

For each frame with a drone alarmed or firing on the fire path, `alarm_radius_m` measures the root mean square distance from the flock's center. The table averages it over those same frames on each path. A negative difference means the flock occupied less space by this measure. With no alarm, the radius comparison stays blank.

## Heat, Spread, and Alignment

For each seed and approach speed, `turn_favored` is true only when the flock with the escape reads less excess heat and ends with a radius no larger than the thermal control's. In `fire_thermal`, that means a negative `excess_k` and a nonpositive `end_radius_m`. With the turn off, the two paths fly the same motion, so `turn_favored` is false. Polarization describes how closely the drones align at the end of the flight.

| **Column** | **What It Holds** |
|---|---|
| `excess_k` | The excess over the ambient temperature at the drones' positions, averaged over every drone and saved frame, in kelvin |
| `end_radius_m` | The root mean square distance of the drones from the flock's center at the last saved frame, in meters |
| `end_polarization` | The flock's polarization averaged over the last 30 s, from 0 with headings scattered to 1 with every drone heading the same way |
| `turn_favored` | Whether the fire path read less excess heat than the thermal path and ended with a radius no larger, for each seed and speed |

## The Speed of the Alarm

For the first continuous pulse, *Thermur* measures each firing drone's distance from the nearest drone that fired first, using their positions at the start of the pulse. It fits that distance against the time each drone first fired. The slope in `front_speed_m_s` gives meters per second, and `front_r2` measures how closely the points follow a straight line. Fewer than three distinct firing times leave both values blank.

A positive slope with `front_r2` close to one is consistent with a front moving outward at a constant speed. The fire itself can set several drones off independently, so the fit alone cannot show that one drone passed its alarm to another. The default plan keeps a frame every half second, so it cannot resolve the order in which drones first seen firing together began.
