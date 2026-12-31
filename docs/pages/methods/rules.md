# The Interaction Rules

Each drone in *Thermur* steers by the sum of a few rules, and each rule reads only what that one drone senses. The controller has a slot for each part of the motion, meaning the heading a drone turns toward, the rate it aligns with each neighbor at, the random increments driving it, the force holding it at a spacing, the contact keeping two drones apart, the roost holding the flock over one place, the speed it flies at, the response to air hotter than the ambient profile, and the escape from the fire. Each slot holds a rule borrowed from another physical system, a starling flock, a school of fish, or a swarm of active particles. An open slot starts from a default and flies each candidate rule against it, keeping a candidate only where the measurements favor it. In the flights below one candidate passes that test, the coupling weighted by motion salience, while every default slot still holds its baseline rule until the composite is calibrated as a whole.

## The Neighbors a Drone Senses

A drone senses its seven nearest neighbors by rank rather than within a fixed range, the topological interaction measured in starling flocks[^ballerini2008a]. It can tell which ranks its radio has filled, even when it reaches a sender's reported position before the packet arrives. For each neighbor it reads the offset, the distance, the velocity, the spin, and the states of the neighbor's noise slot and escape as its radio last heard them, together with the velocity a neighbor held half a second before that for the rule that reads a delay. It also reads the offset of every sender its radio holds, its own position, its own command, its own spin, the states of its own noise slot and its own escape, its own heat strain, the speed the flight sets it to cruise at, and the rate the coupling sets for each neighbor, together with the temperature of the air at its position, that temperature's excess over the ambient profile, the wind and the smoke there, and the distance to the burning front. A rule receives that view and nothing else.

By rank a drone senses the seven nearest of the senders its radio holds, fewer only where it holds fewer than seven, whereas the number within a fixed range swings as a flock gathers and splits. The drawing below flies the front page's flock under a TypeScript copy of the default composite, whose step and radio the site's suite checks against the package's own from the same states and draws. The pointer acts as a falcon through a push the drawing adds beside the composite, and the drawing flies through air holding no fire, where the thermal response and the escape add nothing, so the copy leaves both out. The marked bird's lines run to the nearest seven of the senders its radio holds, ranked by where the radio last heard them, and the upper strip counts them, whereas the ring counts the birds within the fixed range by the distance between the drones the drawing flies.

<!-- neighbors -->

The default cohesion reads one quantity past the seven, the drone's centrality, over every sender its radio holds. The suite checks this with a property test, which moves a drone that another drone cannot hear to a random place still out of that drone's radio range and asserts that the second drone's acceleration and the amplitude of its noise stay the same, under the default composite and under every candidate.

## The Flight

A flight integrates each drone's command and spin under the sum of the slots, and its velocity and position under the plant and the wind below, through the Euler-Maruyama scheme, one step of diffrax's Euler solver at a time, its noise the Brownian increment a virtual Brownian tree draws, which carries the $`\sqrt{\Delta t}`$ scaling of a stochastic differential equation[^higham2001]. Every draw derives from one seed, and several seeds fly together as one batch. The flock launches in a thin horizontal cloud, its axes in the proportion 5.6 to 2.8 to 1 measured on starling flocks, its thin axis vertical[^ballerini2008b]. After each step a drone keeps as its speed the part of its new command along its old one, since a turn taken in one explicit step otherwise adds speed in proportion to the square of the step, and under a heading rule carrying a spin its command turns once more by the change in its spin across the step, which keeps a spin with no friction from gaining energy step by step.

The table is written from the record each flight reads, set under `[tool.thermur.plan]` or through a `--plan.` flag of `thermur fly`, and `mise render` rewrites it.

<!-- plan -->

| **Field** | **Default** | **Bound** | **Holds** |
|---|---|---|---|
| `airspeeds_m_s` | `[6.9, 15.2]` |  | The slowest and the fastest speed at which a drone's speed stays stable under one step of the integrator, in meters per second, the range the centers of starling flocks fly at |
| `axes` | `[5.6, 2.8, 1.0]` |  | The launch cloud's length, width, and depth, in proportion, the thin horizontal shape measured on starling flocks, whose long axis holds no fixed bearing to their motion, launched with its long axis along the course and its thin axis vertical |
| `center_m` | `[1000.0, 1000.0, 150.0]` |  | The center of the launch cloud, east, north, and above the ground, in meters, by default on the parametric threat's course to the front it crosses within two minutes, its height the lowest the launch's center takes, which `clearance_sd` raises for a deeper cloud |
| `clearance_sd` | `4.0` | above 0 | The vertical standard deviations of the launch cloud its center sits at least above the ground, by default 4, past which a Gaussian draw falls for 0.003% of drones, so about one flock of 2,000 in 16 sets a drone on the ground |
| `course_deg` | `180.0` |  | The launch heading in degrees counterclockwise from east, by default west |
| `cruise_m_s` | `10.0` | above 0 | The speed each drone launches and cruises at, in meters per second |
| `drones` | `1000` | at least 1 | The size of the flock, by default near the median of the ten starling flocks of 448 to 2,631 birds the topological interaction was measured on |
| `duration_s` | `120.0` | above 0 | The length of the flight, in seconds |
| `frame_every` | `25` | at least 1 | The number of steps between two kept frames |
| `neighbors` | `7` | at least 1 | The number of topological neighbors each drone senses |
| `reach_m` | `960.0` | above 0 | The horizontal distance from `center_m` the launch draw is clipped to, in meters, by default the settings' roost disk's radius less twice the cruise speed squared over the disk's bound, the distance a drone takes to turn, which keeps the plant's lag inside the disk |
| `resolution_s` | `0.005` | above 0 | The time resolution of the Brownian path, in seconds, which a flight at a smaller `step_s` replays unchanged |
| `scatter_deg` | `10.0` | at least 0 and below 90 | The spread of the launch headings about the course, in degrees |
| `seed` | `0` |  | The value every draw of a flight derives from |
| `seeds` | `4` | at least 1 | The number of launches flown together under `vmap` |
| `settled_s` | `20.0` | at least 0 | The start of the flight a statistic leaves out, in seconds |
| `shape_every_s` | `1.0` | above 0 | The time between the frames a flight's shape is averaged over, in seconds, by default the second between the measurements a study of the starling model averages a flock's shape over |
| `spacing_m` | `15.0` | above 0 | The launch cloud's cube root of the volume per drone, in meters |
| `starling_m` | `0.69` | above 0 | The nearest-neighbor distance of the starling flock the controller's values are taken at, in meters, by default that of the starling model's flock of 781 birds |
| `step_s` | `0.02` | above 0 | The step of the integrator, in seconds |
| `turn_at_s` | `25.0` | at least 0 | The moment the initiating flank starts the turn, in seconds |
| `turn_deg` | `0.0` |  | The angle the initiating flank banks inward through and then holds, in degrees counterclockwise, none by default |
| `turn_fraction` | `0.08` | above 0 and at most 0.5 | The share of drones on the outer flank initiating a turn, banking inward across the flock |
| `turn_ramp_s` | `0.35` | at least 0 | The time over which the initiating flank banks through `turn_deg`, in seconds, at a starling's scale, scaled by `similarity` in flight |
| `turning_deg_s` | `2.0` | above 0 | The rotation of the flock's mean heading, over `turning_window_s`, past which a spontaneous turn counts as started, in degrees per second |
| `turning_window_s` | `5.0` | above 0 | The time over which the flock's mean heading or a drone's heading is read for a turn, in seconds, longer than a step's noise on either |

<!-- /plan -->

## The Starling Scale

Each default the slots hold is a value a starling study states at a starling's scale, and a flight carries every one of them to the drones' scale through one factor. The drone flock is taken as the starling flock magnified at the cruise speed of 10 m/s the starling model flies[^hildenbrandt2010], by the launch's nearest-neighbor distance over the 0.69 m that model's flock of 781 birds holds. The launch's nearest-neighbor distance is the mean distance points at random hold at a given density[^hertz1909], 0.554 times the cube root of the volume per point, averaged over the density of the Gaussian cloud the plan launches, which at a launch spacing of 15 m gives 23.7 m and a factor of 34.4. At one speed a time scales by the same factor as a length, so a slot multiplies each length by the factor, divides each acceleration and each rate by it, divides a spring's stiffness by its square, and divides a noise's amplitude by its square root, which keeps the spread the noise drives in proportion to the spacing. `Composite.from_settings` scales every slot, so a value set under `[tool.thermur]` or through a flag reads at a starling's scale.

## The Plant and the Wind

A drone's autopilot carries its velocity through the air toward its command over a first-order lag of one second[^viragh2014], holding the command within the speeds and the response within the accelerations the PX4 multicopter defaults set, with the horizontal speed raised within PX4's range to the 15.2 m/s of the fastest starling flock measured[^ballerini2008b], and the descent's speed and acceleration raised within PX4's ranges to match the climb's. A bound tighter below than above turns noise of zero mean on a vertical command into a mean climb, which under PX4's own descent bounds lifts a flight of 100 drones to a mean height of 160 m over two minutes against a roost held at 100 m. The plant holds no gravity term, since the autopilot carries the drone's weight, and it holds the drone's own bounds, so the starling scale leaves it as it is. A drone moves over the ground at its velocity through the air plus the wind at its position[^berman2021], so the WRF-SFIRE winds carry the flock in place of a drag force, whereas the parametric threat's air is still. The table is written from the plant's record, set under `[tool.thermur.plant]` or through a `--plant.` flag, and `mise render` rewrites it.

<!-- plant -->

| **Field** | **Default** | **Bound** | **Holds** |
|---|---|---|---|
| `climb_m_s` | `3.0` | above 0 | The fastest climb a command holds, in meters per second, PX4's `MPC_Z_VEL_MAX_UP` |
| `climbing_m_s2` | `4.0` | above 0 | The largest upward acceleration, in meters per second squared, PX4's `MPC_ACC_UP_MAX` |
| `descending_m_s2` | `4.0` | above 0 | The largest downward acceleration, in meters per second squared, PX4's `MPC_ACC_DOWN_MAX`, raised from its default of 3 within the 2 to 15 PX4 allows to match `climbing_m_s2` |
| `descent_m_s` | `3.0` | above 0 | The fastest descent a command holds, in meters per second, PX4's `MPC_Z_VEL_MAX_DN`, raised from its default of 1.5 within the 0.5 to 4 PX4 allows to match `climb_m_s` |
| `lag_s` | `1.0` | above 0 | The time constant over which a drone's velocity relaxes toward its command, in seconds |
| `level_m_s` | `15.2` | above 0 | The fastest horizontal speed a command holds, in meters per second, within the 0 to 20 PX4 allows its `MPC_XY_VEL_MAX` |
| `level_m_s2` | `5.0` | above 0 | The largest horizontal acceleration, in meters per second squared, the ceiling PX4's `MPC_ACC_HOR_MAX` sets in its direct-velocity mode |

<!-- /plant -->

## The Radio

A drone hears its neighbors only through its radio, which broadcasts each drone's state five times a second and delivers it one second late, the sensor update period and the delay of the setup the outdoor drone flock was simulated under[^vasarhelyi2018], whose update period matches the earlier quadcopter flock's[^viragh2014]. A packet arrives only where its sender sat within 50 m of the drone as it was sent, the distance past which the outdoor flock's radios began to lose long runs of packets, nearly every packet arriving from a peer within 20 m. Each drone holds the 16 nearest senders it hears in a table whose size stays the same at any flock size, and the settings refuse a table holding fewer senders than the seven neighbors a drone ranks from it. It learns a sender beyond the table from the neighbor list each member of the table broadcasts, as the Optimized Link State Routing protocol (OLSR) fills its set of 2-hop neighbors, the nodes its own neighbors hear, in section 8.2 of its specification[^clausen2003], and from the 8 drones before it and the 7 after it along a Z-order curve, which orders the broadcasts by interleaving the bits of their coordinates so that drones near one another mostly sit near one another. The radio is a drone's own, so the starling scale leaves its delay, its rate, its loss, its range, and its table as they are. A drone ranks its seven nearest neighbors by the positions it heard, as a starling interacts with a fixed number of the neighbors it perceives[^ballerini2008a], so a neighbor heard from within range may since have flown past it, and a drone that has heard fewer than seven others reads each missing neighbor as one sitting on the drone at its own command. Each packet from each sender is lost with a chance of 0.4, the middle of the 20 to 60% the outdoor flock's radios lost, and a drone keeps the last state it heard from a sender until another packet arrives. A drone hears a sender for three packet periods after its last packet, 0.6 s, and then forgets it, the neighbor hold time of three refresh intervals that the routing protocols of mobile ad hoc networks set[^clausen2003][^clausen2011]. Each packet carries the sender's position, its velocity, its spin, the state of its noise slot, and the state of its escape. The replay that scores each composite's drift delivers every packet sent from within range, keeping the delay. The settings table below is written from the radio's record, set under `[tool.thermur.radio]` or through a `--radio.` flag of `thermur fly`, and `mise render` rewrites it.

<!-- radio -->

| **Field** | **Default** | **Bound** | **Holds** |
|---|---|---|---|
| `delay_s` | `1.0` | at least 0 | The age of a broadcast as it arrives, in seconds |
| `hold_periods` | `3` | at least 1 | The number of packet periods after its last packet for which a receiver keeps hearing a sender, by default the three refresh intervals the mobile ad hoc routing protocols OLSR and NHDP set as the neighbor hold time |
| `loss` | `0.4` | at least 0 and below 1 | The share of the packets between two drones the link loses, each loss drawn apart from every other |
| `range_m` | `50.0` | above 0 | The distance between two drones, as a packet is sent, past which the packet never arrives, in meters, by default the distance past which the outdoor drone flock's radios began to fail |
| `rate_hz` | `5.0` | above 0 | The number of packets each drone sends each second |
| `slots` | `16` | at least 1 | The number of senders each drone's table holds, at least the plan's `neighbors`, by default the smallest of 8, 12, 16, and 24 at which the seven nearest senders a table yields matched an exact search over the same broadcasts for more than 99.5% of the neighbors, measured at 1,000 and 3,000 drones whose velocities scatter by 1.5 m/s, after 12 s under the default link, where it matched 99.70% and 99.65% of them |

<!-- /radio -->

## The Roost

The roost slot keeps the flock flat through the vertical part of the starling model's roost term[^hildenbrandt2010], a pull back toward a band about the roost's height in proportion to the height outside it, and against the drone's climb over the ground at twice the square root of that pull's stiffness, which damps the height critically outside the band, since the starling model tunes its speed's relaxation with that pull so its flocks fly level when nothing turns them, through a lift that rises with speed, and the drone's plant carries no such lift. That model's vertical weight over its bird's mass, 0.2 N per meter over 80 g, reads per meter because the model multiplies it by the height away, although its table of parameters lists it in newtons, and the starling scale carries its 2.5 per square second to 0.0021. That model pulls toward one height, which its authors call arbitrary, and its flocks come out thinner than the flocks over Rome[^hildenbrandt2010], so the band leaves a flock's depth free to grow with its size. The band is 5.33 m deep at a starling's scale, the thickness measured on the starling flock of 781 birds[^ballerini2008b], whose counterpart in the starling model sets that scale, and the starling scale carries it to 183 m. The band's middle sits at the launch's center, 150 m up by default and higher for a flock of more than 1,026 drones, so at the default the band reaches from 58 m to 242 m. The slot also holds the flock over a disk of 1000 m radius around the launch's center, at (1000, 1000) m inside the parametric threat's 4 km by 2 km grid, through a smooth chiral orbital return outside an inner free disk rather than a sign-flipping wall projection[^hildenbrandt2010]. Inside `free_share` (0.6 by default) of the turning radius, the disk's radius less twice the ground speed squared over `bound_m_s2`, no horizontal roost force acts so the flock flies freely across the inner roost. Outside that inner disk, the return ramps quadratically in radial excess up to `bound_m_s2` at and beyond the turning radius, combining the inward radial vector with `orbit` (1.0 by default) times the outward alignment $`(1 + \hat{r} \cdot \hat{h}) / 2`$ along the counterclockwise tangent, normalizing that combination to a unit direction, and projecting it perpendicular to the ground heading. Because the chiral tangent is nonzero and same-signed across the exact radial approach axis, a flock approaching the rim head-on banks coherently in one direction instead of bisecting across the radial line, while a drone already returning straight inward receives zero lateral deflection. Both `free_share` and `orbit` are dimensionless, so the starling scale leaves the horizontal return at the drone flock's own values. The table is written from the slot's record, and `mise render` rewrites it.

<!-- roost -->

| **Field** | **Default** | **Bound** | **Holds** |
|---|---|---|---|
| `band_m` | `5.33` | at least 0 | The depth of the band centered on `height_m` that no pull acts in, in meters, at a starling's scale, by default the thickness measured on the starling flock of 781 birds, whose counterpart in the starling model sets that scale |
| `bound_m_s2` | `5.0` | above 0 | The largest turning acceleration, in meters per second squared, by default the plant's bound on a horizontal acceleration |
| `center_m` | `[1000.0, 1000.0]` |  | The disk's center east and north, in meters, by default the launch's |
| `free_share` | `0.6` | at least 0 and below 1 | The share of the turning radius forming the inner free disk where no horizontal roost return acts |
| `height_m` | `150.0` |  | The height of the band's middle, in meters above the ground, by default that of the launch's center, which `Composite.from_settings` reads from the plan and raises with the launch for a flock of more than 1,026 drones, a value set here holding as it is |
| `margin_k` | `2.85` | above 0 | The heat strain at which the horizontal return ends, in kelvin of body temperature, by default the lowest lethal body temperature of towhees Freeman et al. (2020) report from Dawson (1954), 46.2 C, less the mean of the two body temperatures Torre-Bueno (1976) reports for starlings in flight, 43.35 C |
| `orbit` | `1.0` |  | The chiral tangential share of the orbital return relative to the inward radial pull, positive for counterclockwise banking around the roost |
| `radius_m` | `1000.0` | above 0 | The disk's radius, in meters |
| `settling_s` | `569.0` | above 0 | The time constant of the heat a bird stores, in seconds, by default its heat capacity over its dry heat loss per kelvin, 80 grams at the 3.47 joules per gram and kelvin Léger and Larochelle (2006) take from Hart (1951) for a pigeon's body, over the 10.0 watts Ward et al. (1999) measure from a starling across the 20.5 K between its body and air at 22.8 C |
| `stiffness_per_s2` | `2.5` | at least 0 | The acceleration toward the band per meter outside it, in reciprocal square seconds, at a starling's scale, by default the starling model's vertical weight of 0.2 newtons per meter over its bird's mass of 80 grams, read per meter since the model multiplies it by the height away, although its table of parameters lists it in newtons |
| `unstrained_k` | `298.15` | above 0 | The air temperature past which a bird stores heat, in kelvin, by default 25 C, above which Ward et al. (1999) report wind-tunnel starlings reluctant to fly for long |

<!-- /roost -->

The horizontal return weakens as a drone's own heat strain $`\theta`$, a rise of body temperature, grows. The strain relaxes toward the excess of the air's temperature $`T`$ over 25 C, above which wind-tunnel starlings were reluctant to fly for long[^ward1999], and the return is weighted by the share of the margin $`m`$ to a lethal body temperature that the strain has left:

```math
\tau \, \dot{\theta} = \max(T - 298.15, 0) - \theta, \qquad w = \operatorname{clip}(1 - \theta / m, 0, 1)
```

The margin is 46.2 C, the lowest lethal body temperature of towhees as a later study reports it from Dawson (1954)[^freeman2020], less 43.35 C, the mean of the body temperatures of two starlings in flight[^torrebueno1976]. The time constant $`\tau`$ is a bird's heat capacity, at the value a study of pigeons takes from Hart (1951) for a pigeon's body[^leger2006], over the heat a starling loses per kelvin by convection and radiation[^ward1999]. A drone in air at or below 25 C sheds its strain and takes the roost's pull back at the same rate. Among drones within radio range, the cohesion's pull toward neighbors, strongest at the flock's edge, draws a stray one back, and past that range only the roost does.

## The Speed

The default speed rule is the starling model's speed control[^hildenbrandt2010], which relaxes a drone's speed along its command toward the cruise speed, so a drone left behind in a turn catches up and one pushed ahead falls back, over 1 s toward 10 m/s at a starling's scale, the model's own values, which a later study of that model flies as well[^hemelrijk2011], and which the starling scale carries to 34.4 s. It drives no random increment along the command, so the speed changes only through the relaxation and the plant's bounds. A setting holds every drone at the cruise speed instead, the control under which no speed fluctuates[^cavagna2010], removing the part of every acceleration along the command, and the settings refuse a speed rule whose stiffness at any speed between 6.9 and 15.2 m/s, the range of the mean speeds measured on starling flocks[^ballerini2008b], times the step exceeds two, past which one step widens the gap between two nearly equal speeds there rather than narrowing it. The candidate gives the speed a channel of its own. A drone imitates its neighbors' speeds at the rates the coupling sets, accelerating along its command by the weighted differences between their speeds and its own[^bialek2014], and a marginal potential $`V = \lambda (\lVert v \rVert^2 - v_0^2)^4 / v_0^6`$ holds it about the cruise speed $`v_0`$, its force the gradient of $`-V`$ with respect to the command, whose curvature at $`v_0`$ is zero, so the confinement leaves a small departure from the cruise speed free and restores a large one[^cavagna2022]. A random increment along the command drives the speed at an amplitude of its own, and the starling scale carries its confinement from 0.2 to 0.0058 per second and divides its Brownian amplitude of 1.0 by the square root of the similarity factor to 0.17. At its defaults one step stays within the same bound at every speed from 6.9 to 15.2 m/s. A control flies the default holding every drone at the cruise speed. The trial flies 30, 100, and 200 drones and measures the polarization against the flock's size. The table is written from each rule's record, set under `[tool.thermur.speed]` or through a `--speed.` flag of `thermur fly`, and `mise render` rewrites it.

<!-- speed -->

| **Field** | **Default** | **Bound** | **Holds** |
|---|---|---|---|
| `cruise.fixed` | `False` |  | Whether a flight holds each drone at the cruise speed, leaving no speed to fluctuate |
| `cruise.cruise_m_s` | `10.0` | above 0 | The speed the drone relaxes toward, in meters per second, by default the model's cruise speed of 10 meters per second, which the plan launches the flock at |
| `cruise.relaxation_s` | `1.0` | above 0 | The time over which the drone's speed relaxes toward `cruise_m_s`, in seconds, at a starling's scale, by default the model's speed control of 1 second |
| `marginal.fixed` | `False` |  | Whether a flight holds each drone at the cruise speed, leaving no speed to fluctuate |
| `marginal.amplitude` | `1.0` | at least 0 | The amplitude of the random increments of the speed, in meters per second per root second, at a starling's scale |
| `marginal.confinement_per_s` | `0.2` | above 0 | The strength of the potential, in reciprocal seconds, at a starling's scale |

<!-- /speed -->

With the thermal response, the heat strain, and the escape left out of the composite, 1000 drones over four seeds keep their nearest neighbors 14.5 m away at 120 s and 15.1 m at 300 s on the mean, inside the 12 to 30 m the outdoor flock kept[^vasarhelyi2018], at a polarization of 0.68 to 0.72 and 0.76 to 0.77 across the seeds, below the 0.96 of starling flocks. Launched about a center 150 m up, which clears four times its cloud's vertical deviation of 37.2 m, the settled flock's mean height is 149 m and 148 m, single drones ranging from 21 m to 272 m at 120 s and from 24 m to 293 m by 300 s, so no kept position through 300 s sits under the ground, and none sits outside the roost's disk. A drone is zigging, waiting to, or in its refractory time in 23% and 20% of the frames. A flock's shape is averaged over time, as the starling model's flocks are, each property measured once per second over 30 minutes[^hemelrijk2011]. Read each second past the first 20 s, the largest group the flock splits into stands at 1 to 2.10 to 5.58 through 120 s and 1 to 1.65 to 4.92 through 300 s on the mean over the seeds, its longest axis running 5.34 to 5.77 and 4.62 to 5.20 times its thinnest across the seeds, inside the span of the starling flocks the starling model is checked against[^hildenbrandt2010], whose longest axes run 4.02 to 6.94 times their thinnest, while through 300 s its middle axis stands at 1.52 to 1.73 times its thinnest, below those flocks' 1.90 to 3.58. The shape check compares the longest axis alone, because the longest axis over the thinnest does not depend on flock size in the flocks over Rome behind that span, of 448 to 2631 birds, nor in the starling model's flocks matched to them, whereas the model's middle axis over the thinnest rises with flock size, a dependence the study lists among the model's mismatches with the flocks over Rome[^hildenbrandt2010]. Counting two drones in one group where a chain of hops under 45 m joins them, the flock flies in 39, 41, 41, and 38 groups across the seeds at 120 s and 21, 36, 28, and 29 at 300 s, and read each second past the first 20 s its largest group holds no fewer than 429 to 557 of the drones through 120 s and 454 to 516 through 300 s. A flock of 2000 drones over four seeds, launched about a center 187 m up, holds its largest group's longest axis 4.79 to 5.45 times its thinnest across the seeds through 300 s, 5.11 on the mean, inside the span as well, whereas none of its kept positions sits under the ground, the lowest 19 m above it, and none sits outside the roost's disk.

The tests of a flight fly 100 drones, whose warm flight takes a quarter of the CPU time per simulated second that 1000 drones take. With the same three rules left out, the drones there keep their nearest neighbors 17.5 m away at 120 s and 18.6 m at 300 s, inside the outdoor flock's 12 to 30 m, at a polarization of 0.69 to 0.79 and 0.79 to 0.81. Every drone stays over the roost's disk at every frame, the settled flock's mean height is 149 m and 148 m, single drones ranging from 32 m to 238 m at 120 s and from 40 m to 257 m by 300 s, and a drone is zigging, waiting to, or in its refractory time in 22% and 18% of the frames. The largest group stands at 1 to 1.69 to 4.76 through 120 s and 1 to 1.53 to 3.63 through 300 s on the mean over the seeds, so on the mean over four seeds its longest axis falls inside the starling flocks' span through 120 s and below it through 300 s, the seeds spreading from 3.18 to 5.73 through 120 s and from 2.61 to 5.04 through 300 s, a flock smaller than the smallest of the flocks over Rome. The flock flies in 9, 8, 11, and 5 groups across the seeds at 120 s and 13, 6, 10, and 13 at 300 s. The shape check also flies 448 drones, the smallest of the flocks over Rome, whose longest axis runs 5.58 times its thinnest through 120 s and 5.21 through 300 s on the mean over four seeds, and 1000 drones through 120 s alone, whose longest axis runs 5.58 times its thinnest.

## Contact

Two drones push apart through the separation of the starling model[^hildenbrandt2010], a Gaussian in the distance past a hard sphere, averaged over the neighbors the drone has heard and directed away from each. At a starling's scale the hard sphere's radius is 0.2 m, half a starling's wingspan, the Gaussian's standard deviation of 0.461 m leaves the push at a hundredth of its strength at the separation radius of 1.6 m the model sets for its flock of 781 birds, and the push at full strength is the model's 1 N over its bird's 80 g, which the starling scale carries to 6.9 m, 15.9 m, and 0.36 m/s². The model's equation prints the Gaussian as $`\exp(-(d - r_h)^2 / \sigma^2)`$, whereas its text calls $`\sigma`$ a standard deviation, and the rule takes the text's reading. The contact is fixed rather than open. The table is written from the rule's record, and `mise render` rewrites it.

<!-- contact -->

| **Field** | **Default** | **Bound** | **Holds** |
|---|---|---|---|
| `sphere_m` | `0.2` | above 0 | The radius of the hard sphere, in meters, at a starling's scale, by default half a starling's wingspan |
| `spread_m` | `0.461` | above 0 | The standard deviation of the Gaussian past the hard sphere, in meters, at a starling's scale, by default the one leaving the push at a hundredth of its strength at the separation radius of 1.6 meters the model sets for its flock of 781 birds, `(1.6 - 0.2) / sqrt(2 * ln 100)` |
| `weight_m_s2` | `12.5` | at least 0 | The push at full strength, in meters per second squared, at a starling's scale, by default the model's separation weight of 1 newton over its bird's mass of 80 grams |

<!-- /contact -->

## Heading

The default heading rule is a spinless second-order consensus[^lizarraga2026], which relaxes a drone's velocity toward each neighbor's at the rate the coupling sets and toward the neighbors' mean as well, where the source relaxes toward the whole flock's, and leaves the speed to the speed slot, the cohesion, the contact, the noise, and the roost turning the command only across it. Its pull toward the mean is the source's aggregation strength over its alignment strength per neighbor, 0.01 to 50, times the coupling's rate, so it carries to the drones' scale as the coupling does. It holds no state of its own between steps, so a step costs no more than the pull it sums.

The candidates are the inertial spin model[^cavagna2015], its overdamped limit, three variants of the spin, and alignment on the neighbors' velocities half a second old[^geiss2022]. Under the inertial spin the pull of a drone's neighbors exerts a torque on the drone's spin, the spin carries an inertia $`\chi`$ and a friction $`\eta`$, and the spin turns the command, so a turn crosses the flock as a wave at the neighbor spacing $`a`$ times $`\sqrt{J n_c / (6 \chi)}`$ rather than spreading by diffusion, $`J n_c`$ being the sum of the rates the coupling sets and 6 the three-dimensional coordination factor $`2d`$. Its inertia of 0.00187 s at a starling's scale, 0.064 s at the drones', puts that speed near 30 m/s across the launch, the middle of the 20 to 40 m/s measured on turning starling flocks[^attanasi2014], with $`a`$ the root-mean-square distance to a drone's seven neighbors, 47, 44, and 43 m at the 30, 100, and 200 drones the noise and cohesion trials fly. A turn reaches across a flock of size $`L`$ where $`\eta < a \sqrt{J n_c \chi / 6} / L`$, which with $`L`$ the largest distance between two drones at launch, 256, 493, and 659 m, reads 0.0082, 0.0040, and 0.0029, whereas with the radio's delay and the plant's lag in the loop the spin holds its order only above a friction of 0.069 to 0.091 across those sizes. The friction of 0.3 therefore sits above the bound at every size, and in the trial below the spin carries neither turn to the farthest drones. The cohesion, the contact, and the noise's force turn the command directly, as the force Carruitero et al. add to the velocity's own equation[^carruitero2024], rather than as a torque on the spin, under which a drone's offset from its neighbors answers the cohesion only through the spin's inertia and the flock comes apart. The noise reaches the spin rather than the heading, scaled by $`\sqrt{\eta} / \chi`$, which leaves the overdamped limit's noise at a friction of one as the inertia falls to zero, that limit being a drone's command relaxing toward its neighbors' with no spin carried between steps and its speed held. One variant of the spin adds to the alignment a quartic term in the difference between two velocities, weak under the small differences of spontaneous fluctuation and strong under a turn, calibrated at the three-dimensional inertia to a friction of 0.08 and a quartic strength of 35.0 so large turns travel linearly while spontaneous fluctuations stay damped[^cavagna2026]. The other weights a neighbor ahead of a drone above one behind, so the torques two drones exert on each other differ[^dadhichi2020]. The third applies the friction to the differences between a drone's spin and each heard neighbor's, which conserves the flock's total spin and keeps the spin waves of the ordered phase[^cavagna2024]. The radio carries each drone's spin as it carries its velocity, at the same delay, and a rank no sender fills reads the drone's own spin, so it adds no difference. The friction acts on the mean of the seven differences, where the source sums them over its neighbors, so its scale matches the inertial spin's, and the noise still reaches each drone alone, where the source's reaches each pair of neighbors with opposite signs, so the uniform mode of the flock's spin takes the noise and no friction. The friction acts on differences because the model exists to conserve the total spin, which a friction on each drone's own spin would relax toward zero, as the inertial spin's does, so the on-site friction is the alternative the model leaves out. No friction between 0.003 and 3 holds the polarization at the 0.96 of starling flocks[^cavagna2010] under the radio's delay and the plant's lag. Over four seeds and 60 s the mean at a friction of 0.1 reaches 0.931 at 30 drones, 0.920 at 100, and 0.920 at 200, the highest mean over the three sizes, 0.9235, among the 12 values from 0.003 to 3 tried, against 0.719 at 0.01 and 0.800 at 3, so the range holding 0.96 is empty and the friction is the one nearest it. The trial selects the 8% of drones (`turn_fraction = 0.08`) on the outer flank relative to the flock's mean heading at `turn_at_s`, banks them smoothly inward through 20° and through 90° over 0.35 s at a starling's scale (`turn_ramp_s`, scaled by `similarity` in flight), and holds that turned heading across the crossing window. It measures how far the turn reaches across the flock, how fast it crosses, and `equal_radius_cv`, the coefficient of variation of per-drone turning radii across the crossing window, favored nearest zero for equal-radius paths, each drone's rotation read against the same drone in a flight from the same launch and the same noise with the initiating flank left unturned, so a flock rotating as a whole reads no reach. The reach is favored nearest the whole turn, since a turn crosses a starling flock linearly in time with negligible attenuation[^attanasi2014]. Beside these the trial measures the polarization and the frequency at which the spontaneous velocity correlation $`C(k,\omega)`$ peaks once each mode's mean over the flight is removed, favored nearest zero, where the overdamped Lorentzian measured on starling flocks peaks[^cavagna2026], so a rule whose spontaneous fluctuations travel as spin waves scores below one whose fluctuations relax. The table is written from each rule's record, the overdamped limit declaring no parameter, and `mise render` rewrites it.

<!-- heading -->

| **Field** | **Default** | **Bound** | **Holds** |
|---|---|---|---|
| `consensus.centering` | `0.0002` | at least 0 | The rate at which a drone's velocity relaxes toward its neighbors' mean, as a share of the coupling's mean rate per neighbor, by default the source's aggregation strength of 0.01 over its alignment strength of 50 per neighbor, so it carries to any scale the coupling does |
| `conserved.friction` | `0.1` | above 0 | The friction on the differences in spin, which relaxes a drone's spin toward its neighbors' mean at `friction / inertia_s`, by default the one of the 12 values from 0.003 to 3 tried at which the mean polarization over 30, 100, and 200 drones came nearest 0.96, since none held it at 0.96 |
| `conserved.inertia_s` | `0.00187` | above 0 | The inertia of the spin, in seconds, at a starling's scale, by default the one carrying a turn across the launch at 30 meters per second, the middle of the 20 to 40 measured on turning starling flocks, `7 * 0.904 * 1.264**2 / (6 * 30**2)`, where 1.264 meters is the launch's root-mean-square distance to its seven neighbors at a starling's scale and 6 is the three-dimensional coordination factor `2d` |
| `delayed.lag_s` | `0.5` | above 0 | The age of the neighbor states the slot reads, in seconds |
| `inertialspin.friction` | `0.3` | above 0 | The friction on the spin, which relaxes it at `friction / inertia_s` |
| `inertialspin.inertia_s` | `0.00187` | above 0 | The inertia of the spin, in seconds, at a starling's scale, by default the one carrying a turn across the launch at 30 meters per second, the middle of the 20 to 40 measured on turning starling flocks, `7 * 0.904 * 1.264**2 / (6 * 30**2)`, where 1.264 meters is the launch's root-mean-square distance to its seven neighbors at a starling's scale and 6 is the three-dimensional coordination factor `2d` |
| `nonmutual.friction` | `0.3` | above 0 | The friction on the spin, which relaxes it at `friction / inertia_s` |
| `nonmutual.inertia_s` | `0.00187` | above 0 | The inertia of the spin, in seconds, at a starling's scale, by default the one carrying a turn across the launch at 30 meters per second, the middle of the 20 to 40 measured on turning starling flocks, `7 * 0.904 * 1.264**2 / (6 * 30**2)`, where 1.264 meters is the launch's root-mean-square distance to its seven neighbors at a starling's scale and 6 is the three-dimensional coordination factor `2d` |
| `nonmutual.asymmetry` | `0.5` | at least 0 and at most 1 | The added share of a neighbor's weight per unit cosine of its bearing off the drone's velocity, which takes the weight of a neighbor straight behind to zero at one |
| `quartic.friction` | `0.08` | above 0 | The friction on the spin, which relaxes it at `friction / inertia_s`, calibrated at the three-dimensional spin inertia so spontaneous fluctuations stay overdamped while large turns propagate as solitons |
| `quartic.inertia_s` | `0.00187` | above 0 | The inertia of the spin, in seconds, at a starling's scale, by default the one carrying a turn across the launch at 30 meters per second, the middle of the 20 to 40 measured on turning starling flocks, `7 * 0.904 * 1.264**2 / (6 * 30**2)`, where 1.264 meters is the launch's root-mean-square distance to its seven neighbors at a starling's scale and 6 is the three-dimensional coordination factor `2d` |
| `quartic.quartic` | `35.0` | at least 0 | The strength of the quartic term over the quadratic one, at a difference in velocity equal to the cruise speed |

<!-- /heading -->

The chart below reads the share of the initiating flank's turn that the farthest of five shells of drones turned through under each heading rule, beyond the same drones flown with no turn, the mean across four seeds beside its standard error, from a run of `thermur fly coupling_trial heading_trial` that `mise measure` wrote out, and `mise measure` redraws it from a newer run.

<!-- reach -->

Under every heading rule the farthest drones end the flight turned through under a thirtieth of a 20° turn and under a fortieth of a 90° one beyond the same drones flown with no turn, the default reaching 0.009 and 0.003, the delayed rule 0.004 and 0.003, the nonmutual variant 0.026 and 0.005, the quartic variant 0.026 and 0.020, the inertial spin 0.028 and 0.005, and the conserved spin 0.004 and 0.006. The salience coupling flown under the default heading reaches 0.032 and 0.008. The dial draws neither it nor the conserved spin, since the palette's five hues color the five rules it already draws beside the one in the ink. The overdamped limit, drawn in the ink as the ring second from the outside, reaches 0.005 and 0.003. On three of the four seeds the farthest drones end within 0.011 of a 20° turn of their unturned flight under every rule, so one seed carries most of each mean and the standard errors run from 51% to 86% of the means. Four seeds leave the quartic variant carrying a turn, the 90° one, farther than the default by more than the error, and the salience coupling carrying it farther by 0.0055 against a combined standard error of 0.0053, whereas every other rule stays within error of the default on both.

## Coupling

The default coupling holds one constant rate $`J`$ over every one of a drone's seven neighbors[^bialek2012], at a starling's scale the rate at which a starling's heading relaxes toward its neighbors', inferred from the dynamics of starling flocks[^mora2016] and spread over the seven, $`1 / (7 \cdot 0.158)`$ or 0.904 per second, where 0.158 s is the geometric mean of the flocks' relaxation times, which the starling scale carries to 0.0263. The candidates are a rule that drops each of a drone's seven neighbors past a fixed range once the air at the drone runs hot, after the interactions jackdaws show while mobbing a predator[^ling2019b], a rate that decays with distance even within a rank, after the interactions by physical distance rather than by rank that chimney swifts show[^evangelista2017], and a rate stronger for a neighbor flying abeam than for one ahead or behind, carrying over to alignment the anisotropy of the attraction measured between jackdaws, stronger across their flight than along it[^ling2019c]. A fourth weights each neighbor by its motion salience, how much the neighbor's line of sight turns as the drone sees it, after jackdaw and chimney swift flocks, whose velocities converged faster on neighbors of higher salience[^xiao2024]. The salience is the rate at which the angle between the line of sight to a neighbor now and at the start of a window of 0.5 s turns, times the forward weighting $`((1 + \hat{v} \cdot \hat{x}) / 2)`$ of the bearing at each end of the window, with $`\hat{v}`$ the drone's heading and $`\hat{x}`$ the unit line of sight, to the power $`\alpha`$ of 1, one of the 0, 1, and 10 the source applies. The neighbor's position at the start of the window is its position now less the mean of its velocity now and a window earlier over the window, as the radio carries that delayed velocity already, and the drone's own velocity stands for its own at the start, since the radio carries no earlier state of the drone's own. The weights are the saliences over their sum, scaled so the rates sum to the constant coupling's sum of 7 times 0.904, and a flock in which no line of sight turns takes the constant rates. The trial flies the metric rule with its onset below any excess, so from launch it drops each of a drone's seven neighbors past 25 m, and flies 100 drones launched at spacings of 10, 15, and 25 m and measures how far the polarization departs from the 0.96 of starling flocks[^cavagna2010] across the densities, as the root-mean-square departure over the three spacings, and how alignment between two drones falls with the neighbor's rank. The departure grows with how far the polarization sits from 0.96 as well as with how much it changes as the flock thins, so a rule holding the flock disordered at every spacing scores poorly however little its polarization changes, since order is compared across densities only within the ordered phase, as a topological flock's local order is read against its local density[^ginelli2010]. The table is written from each rule's record, and `mise render` rewrites it.

<!-- coupling -->

| **Field** | **Default** | **Bound** | **Holds** |
|---|---|---|---|
| `constant.coupling_per_s` | `0.904` | at least 0 | The rate at which a drone aligns with each neighbor, in reciprocal seconds, at a starling's scale, by default the relaxation rate inferred from the dynamics of starling flocks spread over 7 neighbors, `1 / (7 * 0.158)`, where 0.158 seconds is the geometric mean of the flocks' relaxation times |
| `anisotropic.across` | `1.0` | at least 0 | The added share of `coupling_per_s` for a neighbor directly abeam |
| `anisotropic.coupling_per_s` | `0.3` | at least 0 | The rate at which a drone aligns with a neighbor directly ahead, in reciprocal seconds |
| `metric.coupling_per_s` | `0.6` | at least 0 | The rate at which a drone aligns with each neighbor it weights, in reciprocal seconds |
| `metric.onset_k` | `5.0` |  | The excess air temperature past which the rule turns metric, in kelvin |
| `metric.range_m` | `25.0` | above 0 | The distance within which a neighbor counts while the rule is metric, in meters |
| `salient.lag_s` | `0.5` | above 0 | The length of the window, in seconds, by default the delay of the delayed heading |
| `salient.alpha` | `1.0` | at least 0 | The power of the forward weighting, which gives a neighbor straight ahead one and a neighbor straight behind zero, and applies none at zero |
| `salient.coupling_per_s` | `0.904` | at least 0 | The mean rate at which a drone aligns with its neighbors, in reciprocal seconds, the constant coupling's rate |
| `weighted.coupling_per_s` | `1.2` | at least 0 | The rate at which a drone would align with a neighbor at no distance, in reciprocal seconds |
| `weighted.range_m` | `20.0` | above 0 | The distance over which the rate falls by a factor of e, in meters |

<!-- /coupling -->

The chart below reads the polarization each coupling rule held at each launch spacing, the mean across four seeds beside its standard error, from the same run, and `mise measure` redraws it from a newer run.

<!-- polarization -->

The constant rule holds the polarization at 0.980 at the densest launch and 0.971 at the middle, falling to 0.936 at the sparsest, below the 0.96 of starling flocks. The anisotropic rule holds 0.998, 0.995, and 0.978 and the distance-weighted rule 0.997, 0.994, and 0.969, whereas the metric rule, dropping every neighbor past 25 m, falls from 0.993 to 0.928 as the flock thins. The salience rule holds 0.985, 0.973, and 0.952, nearer the 0.96 of starling flocks than the constant rule at the sparsest launch. Between two measured spacings the chart draws the straight line between them, which no flight measured, and three spacings over four seeds leave each rule's curve coarse.

## Noise

The default noise drives every drone's command with one amplitude, and the polarization it is measured against is the $`0.96 \pm 0.03`$ of starling flocks[^cavagna2010]. At a starling's scale the amplitude is $`10\sqrt{2T}`$ m/s per root second at 10 m/s, where the temperature $`T`$ of 0.0301 is the relaxation rate $`1 / 0.158`$ over the product of 12.13 and 17.31, the medians of the interaction range and of the coupling over the temperature inferred from starling flocks[^mora2016], which gives 2.455 and at the starling scale 0.419.

Beside that noise the default holds the zig of a starling model's waves of agitation[^hemelrijk2015], a push to one side across the heading for 0.25 s and back for 0.30 s at the model's zig force of 1 N over its bird's 80 g, followed by 1 s in which the drone starts no other. That model sets its zigs off with a predator and reproduces the wave speeds of 3.66 to 25.24 m/s measured on starling flocks under attack[^procaccini2011], whereas here a drone starts one in two ways. It zigs away from the rim once the roost's turn reaches the zig's push, after a starling's reaction time of 0.076 s, and it copies the zig of a neighbor it hears zigging, toward the side most of its zigging neighbors push, after that reaction time and the 0.05 s a starling takes to recognize a neighbor's zig, less the radio's delay. Each zigging neighbor sets the drone off within one zig with the chance one over the neighbor count, so each zig sets off one more on the mean, the critical branching ratio of an excitable network[^kinouchi2006]. Schools of fish relay startles at a branching ratio below one[^poel2022], and fish shoals dive in cascades that a model of excitable fish set off spontaneously and by their neighbors reproduces near its critical point[^gomeznava2023]. The starling model's lateral roost force turns its birds back over the roost without a zig[^hildenbrandt2010], and a starling model steering by orientation produces waves without a predator or a zig copied between birds[^hoetzlein2024]. The starling scale carries the push to 0.363 m/s², the push to the side to 8.60 s and back to 10.32 s, the refractory time to 34.4 s, the reaction time to 2.61 s, and the time to recognize a zig to 1.72 s. The candidates are a random force that decorrelates over a persistence time[^caprini2021], noise that grows with the disagreement among a drone's neighbors, the noise of a finite number of interacting animals[^jhawar2020], and noise added to the neighbors' summed heading before it is normalized, whose influence falls as the neighbors agree[^chate2008]. The trial flies 30, 100, and 200 drones and measures the polarization against the flock's size and the rate at which the flock turns of its own accord. The table is written from each rule's record, and `mise render` rewrites it.

<!-- noise -->

| **Field** | **Default** | **Bound** | **Holds** |
|---|---|---|---|
| `zig.amplitude` | `2.455` | at least 0 | The amplitude, in meters per second per root second, at a starling's scale, by default `10 * sqrt(2 * T)` at 10 meters per second, the temperature `T` of 0.0301 being the relaxation rate `1 / 0.158` over the product of 12.13 and 17.31, the medians of the interaction range and of the coupling over the temperature inferred from starling flocks |
| `zig.accel_m_s2` | `12.5` | at least 0 | The push across the heading, in meters per second squared, at a starling's scale, by default the model's zig force of 1 newton over its bird's mass of 80 grams |
| `zig.back_s` | `0.3` | above 0 | The time the drone pushes back toward its first heading, in seconds, at a starling's scale |
| `zig.branching` | `1.0` | at least 0 | The mean number of drones each zig sets off among the neighbors hearing it, by default the critical branching ratio of an excitable network |
| `zig.cue_s` | `0.05` | at least 0 | The time a drone takes to recognize a neighbor's zig, in seconds, at a starling's scale |
| `zig.reaction_s` | `0.076` | at least 0 | The time between a cue and the start of the zig, in seconds, at a starling's scale, by default the reaction time of a starling |
| `zig.refractory_s` | `1.0` | at least 0 | The time after a zig during which the drone starts none, in seconds, at a starling's scale |
| `zig.side_s` | `0.25` | above 0 | The time the drone pushes to its side, in seconds, at a starling's scale |
| `intrinsic.copying_per_s` | `1.0` | at least 0 | The rate at which a drone copies a neighbor, in reciprocal seconds |
| `intrinsic.spontaneous` | `3.7` | at least 0 | The amplitude where every neighbor agrees, in meters per second per root second |
| `persistent.persistence_s` | `1.0` | above 0 | The time over which the force decorrelates, in seconds |
| `persistent.strength_m_s2` | `3.8` | at least 0 | The root-mean-square force per axis, in meters per second squared |
| `vectorial.amplitude` | `4.1` | at least 0 | The amplitude where the neighbors fly as one, in meters per second per root second |
| `vectorial.floor` | `0.3` | above 0 | The smallest length the mean neighbor heading divides by, near the length of the mean of a neighbor count of random headings |

<!-- /noise -->

## Cohesion

The default cohesion is the starling model's[^hildenbrandt2010], a pull along the bearings of the neighbors outside the hard sphere and outside a blind angle of 90° behind the drone, summed and divided by the count of the heard neighbors outside the blind angle, those inside the hard sphere among them, and scaled by the drone's centrality, the length of the mean bearing of every sender the drone's radio holds, so a drone at the flock's edge pulls hardest and one inside it hardly at all. The model reads centrality over every bird within twice its interaction range, a set its authors call arbitrary, and the rule reads it over the senders the drone's radio holds, at most the 16 nearest it still hears within the radio's 50 m range. At a starling's scale its hard sphere is the contact's 0.2 m and its pull at a centrality of one is the model's 1 N over 80 g, which the starling scale carries to 6.9 m and 0.36 m/s². The candidates are linear springs of nonzero rest length to each neighbor, from active elastic matter[^ferrante2013], a spring toward the neighbors' centroid, the cohesion a vision-based drone flock flies[^schilling2021], an attraction that depends on a neighbor's distance and bearing, as fitted to pairs of fish[^calovi2018], and optical-depth projection cohesion (`Projection`), after the visual-projection model of starling flocks[^pearce2014]. `Projection` evaluates Beer-Lambert radiative-transfer optical depth across an antipodally symmetric 64-direction Fibonacci sphere from the bearings and distances of every sender the drone's `Observation` holds, assigning each heard sender angular radius $`\arctan(\text{radius\_m} / d)`$ and peak on-axis optical depth `opacity_scale` (3.0, giving 95% on-axis opacity). From the resulting sky transmittance $`T_m = \exp(-\tau_m)`$ and silhouette opacity $`O_m = 1 - T_m`$, it combines silhouette edge-contrast steering along the discrete spherical contrast gradient with homeostatic gradient descent on the radiative-transfer sky visibility toward `target_visibility` near marginal opacity, pulling sparse peripheral drones inward and pushing overly occluded interior drones outward toward the border shell. Under `.scaled(factor)`, `Projection` multiplies `radius_m` by `factor` and divides both `edge_m_s2` and `homeostasis_m_s2` by `factor`, keeping angular cross-sections invariant across scale while remaining strictly local to `Observation`. Under the default 50 m radio horizon (`Radio.range_m = 50 m`), silhouettes beyond 50 m are truncated and peripheral drones launched past 50 m start out of contact, whereas onboard omnidirectional vision with a 150 m silhouette range[^schilling2021] keeps every drone in sight and holds 100 to 400 drones over 120 s at `giant_fraction` of 0.995 to 1.000, `border_density` of 1.60 to 12.37, `sky_visibility` of 0.261 to 0.378, and `group_aspect_ratios[2]` of 4.05 to 4.49 across four seeds. A control flies the default with the coupling off, since attraction alone can order a flock[^caprini2023]. The trial flies 30, 100, and 200 drones and measures the nearest-neighbor distance against the flock's size, the density at the flock's border over that at its center, the height of the first peak of the pair distribution $`g(r)`$, the number of groups a small flock splits into, the share of drones in the largest connected component (`giant_fraction`), and the mean unoccluded sky fraction (`sky_visibility`) over the 64-direction sphere. The table is written from each rule's record, and `mise render` rewrites it.

<!-- cohesion -->

| **Field** | **Default** | **Bound** | **Holds** |
|---|---|---|---|
| `centered.blind_deg` | `90.0` | at least 0 and below 360 | The angle behind the drone within which a neighbor is left out, in degrees, by default the model's 45 degrees to either side |
| `centered.sphere_m` | `0.2` | above 0 | The radius of the hard sphere within which a neighbor pulls nothing, in meters, at a starling's scale, by default half a starling's wingspan |
| `centered.weight_m_s2` | `12.5` | at least 0 | The pull of a drone at a centrality of one, in meters per second squared, at a starling's scale, by default the model's cohesion weight of 1 newton over its bird's mass of 80 grams |
| `centroid.stiffness_per_s2` | `0.1` | at least 0 | The acceleration per meter of offset from the centroid, in reciprocal square seconds |
| `elastic.rest_m` | `18.0` | above 0 | The spring's rest length, in meters |
| `elastic.stiffness_per_s2` | `0.024` | at least 0 | The acceleration per meter of stretch, in reciprocal square seconds |
| `fitted.bearing` | `0.5` | at least 0 | The share by which a neighbor ahead pulls harder and one behind pulls less |
| `fitted.range_m` | `40.0` | above 0 | The distance past which the attraction falls, in meters |
| `fitted.rest_m` | `18.0` | above 0 | The distance at which the attraction changes sign, in meters |
| `fitted.stiffness_per_s2` | `0.024` | at least 0 | The acceleration per meter past `rest_m`, in reciprocal square seconds |
| `projection.edge_m_s2` | `6.0` | at least 0 | The steering weight toward silhouette edge contrast, in meters per second squared, at a starling's scale |
| `projection.homeostasis_m_s2` | `220.0` | at least 0 | The steering weight regulating perceived sky visibility toward `target_visibility`, in meters per second squared, at a starling's scale |
| `projection.opacity_scale` | `3.0` | above 0 | The peak single-bird optical depth along a sender's center ray, dimensionless, setting a single silhouette at 95% opacity on axis |
| `projection.radius_m` | `0.34` | above 0 | The angular reference silhouette radius of a neighbor, in meters, at a starling's scale |
| `projection.target_visibility` | `0.5` | above 0 and below 1 | The target local unoccluded sky fraction evaluated over the senders in `Observation`, holding global flock visibility near marginal opacity |

<!-- /cohesion -->

## The Thermal Response

The thermal response borrows the way a school of fish tracks a field of light no single fish resolves[^berdahl2013]. Each fish slows in the dark it seeks and follows its neighbors far more than the light, so the school turns toward its slower side, and agents adjusting their speed alone reproduce the result. A drone reads only the excess of the air over the ambient profile at its own position, so it cannot tell where the heat lies. It speeds up along its command by 0.26 m/s² per kelvin of excess at a starling's scale and aligns with each neighbor faster by a twentieth of the coupling's rate per kelvin, so the difference in speed and alignment across a flock can steer it toward cooler air. The push holds the command where the cruise's pull back toward 10 m/s over its relaxation time balances it, so at the parametric threat's anomaly of 20 K it holds the drone at the plant's level bound of 15.2 m/s, and the alignment doubles. The push divides by the factor magnifying the flock as the relaxation time multiplies by it, about 0.0076 m/s² per kelvin at the drones' scale, so an excess holds the same speed at either scale, while the alignment, a share of the coupling's rate, stays as it is. Air cooler than the ambient profile reads as no excess. The table is written from the slot's record, set under `[tool.thermur.thermal]` or through a `--thermal.` flag of `thermur fly`, and `mise render` rewrites it.

<!-- thermal -->

| **Field** | **Default** | **Bound** | **Holds** |
|---|---|---|---|
| `aligning_per_k` | `0.05` | at least 0 | The rise of the rate at which a drone aligns with each neighbor, as a share of the coupling's rate per kelvin of excess, by default the value doubling the rate at the parametric threat's anomaly of 20 K |
| `speeding_m_s2_k` | `0.26` | at least 0 | The acceleration along a drone's command per kelvin of excess, in meters per second squared, at a starling's scale, by default the value holding the cruise's steady speed at the plant's level bound at the parametric threat's anomaly of 20 K, the 5.2 m/s from the cruise's 10 m/s to the bound's 15.2 m/s over 20 K and the cruise's relaxation of 1 s, or about 0.0076 at a drone flock's scale |

<!-- /thermal -->

## The Escape

The escape is an excitable medium on the neighbor graph, each drone a cell of a Greenberg-Hastings medium[^greenberg1978] that rests, fires, and then turns refractory, the structure that carries a stadium's Mexican wave from one person to the next[^farkas2002]. A drone moves through four states, resting, alarmed, firing, and refractory, as the birds of a starling escape model do[^papadopoulou2026]. Its alertness relaxes over 1 s toward a stimulus only the fire produces, $`e^{-\sqrt{d / d_a}}`$ of the distance $`d`$ to the burning front, the model's falloff $`e^{-\sqrt{d} / \sigma}`$ with $`\sigma = \sqrt{d_a}`$, and the drone is alarmed while that alertness holds at or above $`e^{-1}`$, so within $`d_a`$ of the front once it settles. The distance $`d_a`$ defaults to the radio's 50 m range, and air holding no front reads as no stimulus. At the end of the step in which a resting or alarmed drone first hears a neighbor firing, it starts a countdown. The wait is the reaction time, 0.076 s at a starling's scale, or one step where that is longer, so each link of the wave takes the radio's delay before the drone hears and the reaction after. The drone fires at the end of the first step that exhausts the countdown. An alarmed drone that hears no neighbor firing also fires on its own at its alertness once per firing and refractory time, only while the stimulus stands above its alertness, so only a drone whose reading rises along its own path fires unprompted. A drone fires for the firing time and then rests from firing for the refractory time, the states its neighbors hear.

The turn is off by default, so the states pass from drone to drone while no command changes, and it stays off until a sweep on [The Escape From Fire](../results/escape.md) favors it. With `turning` set, every drone, in every state, turns horizontally, perpendicular to its horizontal heading, toward lower alertness at an angular rate equal to its alertness times $`\pi`$ radians per `firing_s`, multiplying that rate by its horizontal speed and adding no vertical acceleration, so the turn is strongest at the front and vanishes far from it. The turn side comes from the horizontal direction down the plane a drone fits by least squares, with an intercept, to the alertness each neighbor it hears reports against that neighbor's horizontal offset, so it emerges from neighbors reading different distances from the front, as a school of fish tracks a light field no one fish resolves[^berdahl2013]. A drone turns toward the side of its horizontal heading on which that plane falls, holds its course where it hears fewer than three neighbors, their offsets span no plane, or the downward slope points straight ahead, and turns to its left where the downward slope lies straight behind it. The starling scale carries the reaction time to 2.61 s and the firing and refractory times to 20.9 s each, dividing the turn rate by the same factor while leaving `alarm_m` and `relaxation_s` unchanged.

A starling agitation wave lasts $`3.5 \pm 0.23`$ s across $`2.88 \pm 0.19`$ pulses, each a mean and its standard error[^storms2019], so the firing time and the refractory time each default to half of the 1.22 s the wave lasts per pulse, at a starling's scale. That sum limits each drone's own firing frequency to at most once per starling pulse period, distinct from the duration of a flock-wide pulse. The table is written from the slot's record, set under `[tool.thermur.escape]` or through a `--escape.` flag of `thermur fly`, and `mise render` rewrites it.

<!-- escape -->

| **Field** | **Default** | **Bound** | **Holds** |
|---|---|---|---|
| `alarm_m` | `50.0` | above 0 | The distance to the burning front within which a drone's alertness settles at or above the alarm, in meters at a drone's own scale, by default the radio's range |
| `firing_s` | `0.607638888888889` | above 0 | The time a drone fires, in seconds, at a starling's scale, by default half the time a starling agitation wave lasts per pulse, 3.5 s across 2.88 pulses |
| `reaction_s` | `0.076` | at least 0 | The time between hearing a firing neighbor and firing, in seconds, at a starling's scale, by default the reaction time of a starling |
| `refractory_s` | `0.607638888888889` | above 0 | The time after firing during which the drone fires no more, in seconds, at a starling's scale, by default the other half of that time, limiting each drone's own firing rate to at most once per starling pulse period rather than once per flock-wide pulse |
| `relaxation_s` | `1.0` | above 0 | The time over which the alertness relaxes toward the stimulus, in seconds, by default the reciprocal of the starling model's decay rate of 1 per second |
| `turning` | `False` |  | Whether each drone turns down the alertness its neighbors report, off by default until a fire sweep favors the turn, leaving the states to pass from drone to drone while no command changes |

<!-- /escape -->

## Choosing Among Candidates

A trial flies the default and each candidate for 60 s under each of three conditions over four seeds, and keeps a candidate only where no measurement leaves it worse than the default by more than the standard error of the two means across seeds and at least one leaves it better by more than that error. Beside the measurements, each composite's flight is replayed for 10 s through the drift of every composite in the trial, which gives a one-step likelihood for likelihood ranking[^torney2018] and the coefficient of each drift in a regression of the replayed accelerations on all of them, the force inference that builds a model from trajectories[^ferretti2020][^gerardos2025]. Each trial's table also carries how alignment between two drones falls with their distance, the time over which a drone's departure from the flock's heading stays correlated with itself, and the polarization of every seed, whose spread shows how far one launch strays from another. A trial reports these and chooses with none of them, since no goal for any of them has yet been set from a starling measurement.

The figures below are the means across seeds that `thermur fly cohesion_trial coupling_trial heading_trial noise_trial speed_trial` prints.

| **Slot** | **Rule** | **Measured** |
|---|---|---|
| Cohesion | Centered, the default | *3.75 groups at 30 drones and 8.00 at 100, giant fraction 0.885, border density 2.67 of the center's at 100, sky visibility 0.442, $`g(r)`$ peak 1.66 times its mean* |
| Cohesion | Centroid spring | *11.25 groups at 30 and 22.50 at 100, giant fraction 0.728, border density 0.58, sky visibility 0.641, peak 1.74* |
| Cohesion | Elastic springs | *14.50 groups at 30 and 28.50 at 100, giant fraction 0.545, border density 0.36, sky visibility 0.679, peak 1.32* |
| Cohesion | Fitted attraction | *13.75 groups at 30 and 27.75 at 100, giant fraction 0.547, border density 0.40, sky visibility 0.677, peak 1.61* |
| Cohesion | Optical-depth projection | *4.00 groups at 30 and 7.75 at 100, giant fraction 0.910, border density 2.45, sky visibility 0.498, peak 2.28* |
| Cohesion | Coupling off | *11.75 groups at 30 and 23.75 at 100, giant fraction 0.610, border density 0.86, sky visibility 0.673, polarization 0.94 to 0.96* |
| Coupling | Constant, the default | *Polarization 0.980 at the densest launch, 0.971 at the middle, and 0.936 at the sparsest* |
| Coupling | Anisotropic | *Polarization 0.998, 0.995, and 0.978* |
| Coupling | Metric | *Polarization 0.993, 0.972, and 0.928* |
| Coupling | Weighted by distance | *Polarization 0.997, 0.994, and 0.969* |
| Coupling | Weighted by salience | *Polarization 0.985, 0.973, and 0.952* |
| Heading | Consensus, the default | *The farthest drones turning through 0.009 of a 20° turn and 0.003 of a 90° one beyond the same drones flown with no turn, polarization 0.971* |
| Heading | Conserved spin | *0.004 and 0.006, polarization 0.920* |
| Heading | Delayed | *0.004 and 0.003, polarization 0.971* |
| Heading | Inertial spin | *0.028 and 0.005, polarization 0.980* |
| Heading | Nonmutual | *0.026 and 0.005, polarization 0.978* |
| Heading | Overdamped | *0.005 and 0.003, polarization 0.969* |
| Heading | Quartic | *0.026 and 0.020, polarization 0.981* |
| Heading | Salience coupling under the default heading | *0.032 and 0.008, polarization 0.973* |
| Noise | Zig, the default | *Polarization 0.972, 0.971, and 0.968 at 30, 100, and 200 drones, no spontaneous turn at 100* |
| Noise | Intrinsic | *Polarization 0.18, 0.09, and 0.06, no spontaneous turn at 100* |
| Noise | Persistent | *Polarization 0.17, 0.09, and 0.07, turning 0.01 times a second at 100* |
| Noise | Vectorial | *Polarization 0.18, 0.09, and 0.07, turning 0.02 times a second* |
| Speed | Cruise, the default | *Polarization 0.972, 0.971, and 0.968 at 30, 100, and 200 drones* |
| Speed | Marginal | *Polarization 0.974, 0.972, and 0.967* |
| Speed | Held at the cruise speed | *Polarization 0.974, 0.968, and 0.967* |

Under the chiral orbital roost and the default 50 m radio horizon, the default `Centered` flock at 100 drones over 60 s holds a giant fraction of 0.885 across 8.00 groups with border density 2.67 and sky visibility 0.442, where starling flocks sit denser at their border[^ballerini2008b] and near marginal opacity[^pearce2014]. A trial scales each candidate from a starling's scale through `.scaled(factor)` as `Composite.from_settings` scales the default, carrying lengths by the similarity factor, rates and accelerations by its reciprocal, spring stiffnesses by its inverse square, and Brownian amplitudes by its inverse square root across every candidate class (`Anisotropic`, `Weighted`, `Metric`, `Intrinsic`, `Persistent`, `Vectorial`, `Centroid`, `Elastic`, `Fitted`, `Projection`, `Marginal`, `Salient`, and the inertial spin variants). The centroid spring, elastic springs, and fitted attraction fragment further, holding giant fractions of 0.545 to 0.728, border densities of 0.36 to 0.58, and sky visibility of 0.641 to 0.679, and fail. Under the 50 m radio horizon, `Projection` raises the 100-drone giant fraction from 0.885 to 0.910, lowers 100-drone groups from 8.00 to 7.75, and lifts the $`g(r)`$ peak from 1.66 to 2.28, while truncated silhouettes past 50 m leave the flock's sky visibility at 0.498 against `Centered`'s 0.442 so it does not pass `cohesion_trial` at the 50 m radio horizon. With a 150 m omnidirectional vision range[^schilling2021], `Projection` holds 100 to 400 drones cohesive near marginal opacity, with `giant_fraction` of 0.995 to 1.000, `border_density` of 1.60 to 12.37, `sky_visibility` of 0.261 to 0.378, and `group_aspect_ratios[2]` of 4.05 to 4.49.

The anisotropic and the distance-weighted rates hold an alignment flatter across the ranks than the constant rate by more than the error, yet each holds the polarization nearer one at every spacing, a root-mean-square departure from 0.96 of 0.0316 and 0.0297 against the default's 0.0195, each farther than the default by 8 to 9 times the combined standard error of the two means, so neither passes. The metric rule loses order at the sparsest launch, departing 0.032 from 0.96, and fails as well. The salience rule holds the polarization nearer 0.96 than the default by 0.0021 against a combined standard error of 0.0013 and the alignment steadier across the spacings by 0.0067 against 0.0053, with no measure leaving it worse, so it passes the coupling trial, and under the default heading it carries the 90° turn farther than the default by 0.0055 against 0.0053 with no measure worse, so it passes there by a narrower margin. The composite still flies the constant rate, since the trial flies each candidate with every other slot at its default and has not flown the salience rate under the composite's other candidates. No heading rule passes. The overdamped limit holds a spontaneous polarization of 0.969, 0.0023 nearer the 0.96 of starling flocks than the default's 0.971, which falls short of the combined standard error of 0.0024, and every other measurement leaves it within error of the default, so more seeds could turn it into a pass. The conserved spin holds a spontaneous polarization of 0.920, farther from 0.96 than the default's by 0.029 against a combined standard error of 0.0123, and carries neither turn farther by more than the error, so it fails. The inertial spin and its first two variants hold a spontaneous polarization farther from 0.96 than the default by more than the error, 0.978 to 0.981, and none carries the 20° turn farther by more than the error, so each fails, and the delayed rule stays within error of the default on every measurement. No rule carries either turn across the flock. The speed of the turn reads its fallback of zero under every rule, since in no flight did three of the five shells of drones around the turning drone turn through half of the turn at distinct times, so no fit through their times gives an outward speed, and the speed no longer separates the rules. The spontaneous correlation of every rule peaks at 0.025 Hz, the lowest frequency the 40 s each settled flight spans resolves, where fluctuations relaxing with no wave peak, so the frequency separates no rule either and would only mark one growing a spin wave. The trial cannot show a turn that crosses part of the flock and fades, since the reach reads the farthest shell at the flight's end, 35 s after the turn, nor a collective turn, since the turned drone holds its command and flies off from its neighbors. The intrinsic and the vectorial noises and the persistent force each drive the polarization to 0.06 to 0.18 and break the flock into 4 to 23 groups, so no candidate noise passes. The marginal speed holds the polarization within error of the cruise control's at 30, 100, and 200 drones, so no measurement leaves it better and it fails.

On every replayed flight the composite that flew it ranks first by one-step log-likelihood or ties for first. The margin over the default reaches 0.03 to 0.05 where a spring pulls toward the neighbors, 0.01 under the fitted attraction and on the flight flown with the coupling off, and 0.03 to 0.06 under a candidate coupling but the salience rule, which ties the default, since at one 0.02 s step per frame the Brownian increment dominates each step's residual. On a flight under the inertial spin or any variant, whose spin the replay reads, the four forms of the spin rank first by 2.9 to 3.9 over every spinless rule, and among themselves they tie, as the spinless heading rules do on their own flights. The default, intrinsic, and vectorial noises tie, and so do the speed rules, because the replay reads only the drift, whereas on the flight flown with the persistent force its own composite ranks first by 2.12.

[^ballerini2008a]: Ballerini et al. 2008. "Interaction ruling animal collective behavior depends on topological rather than metric distance: Evidence from a field study." *Proceedings of the National Academy of Sciences* 105(4): 1232–1237. <https://doi.org/10.1073/pnas.0711437105>

[^higham2001]: Higham 2001. "An Algorithmic Introduction to Numerical Simulation of Stochastic Differential Equations." *SIAM Review* 43(3): 525–546. <https://doi.org/10.1137/S0036144500378302>

[^ballerini2008b]: Ballerini et al. 2008. "Empirical investigation of starling flocks: a benchmark study in collective animal behaviour." *Animal Behaviour* 76(1): 201–215. <https://doi.org/10.1016/j.anbehav.2008.02.004>

[^hildenbrandt2010]: Hildenbrandt et al. 2010. "Self-organized aerial displays of thousands of starlings: a model." *Behavioral Ecology* 21(6): 1349–1359. <https://doi.org/10.1093/beheco/arq149>

[^hertz1909]: Hertz 1909. "Über den gegenseitigen durchschnittlichen Abstand von Punkten, die mit bekannter mittlerer Dichte im Raume angeordnet sind." *Mathematische Annalen* 67(3): 387–398. <https://doi.org/10.1007/BF01450410>

[^viragh2014]: Virágh et al. 2014. "Flocking algorithm for autonomous flying robots." *Bioinspiration & Biomimetics* 9(2): 025012. <https://doi.org/10.1088/1748-3182/9/2/025012>

[^berman2021]: Berman et al. 2021. "Transport barriers to self-propelled particles in fluid flows." *Physical Review Fluids* 6(1): L012501. <https://doi.org/10.1103/PhysRevFluids.6.L012501>

[^vasarhelyi2018]: Vásárhelyi et al. 2018. "Optimized flocking of autonomous drones in confined environments." *Science Robotics* 3(20): eaat3536. <https://doi.org/10.1126/scirobotics.aat3536>

[^clausen2003]: Clausen and Jacquet 2003. "Optimized Link State Routing Protocol (OLSR)." RFC 3626. <https://doi.org/10.17487/RFC3626>

[^clausen2011]: Clausen et al. 2011. "Mobile Ad Hoc Network (MANET) Neighborhood Discovery Protocol (NHDP)." RFC 6130. <https://doi.org/10.17487/RFC6130>

[^ward1999]: Ward et al. 1999. "Heat transfer from starlings *Sturnus vulgaris* during flight." *Journal of Experimental Biology* 202(12): 1589–1602. <https://doi.org/10.1242/jeb.202.12.1589>

[^freeman2020]: Freeman et al. 2020. "Extreme hyperthermia tolerance in the world's most abundant wild bird." *Scientific Reports* 10(1): 13098. <https://doi.org/10.1038/s41598-020-69997-7>

[^torrebueno1976]: Torre-Bueno 1976. "Temperature regulation and heat dissipation during flight in birds." *Journal of Experimental Biology* 65(2): 471–482. <https://doi.org/10.1242/jeb.65.2.471>

[^leger2006]: Léger and Larochelle 2006. "On the importance of radiative heat exchange during nocturnal flight in birds." *Journal of Experimental Biology* 209(1): 103–114. <https://doi.org/10.1242/jeb.01964>

[^hemelrijk2011]: Hemelrijk and Hildenbrandt 2011. "Some causes of the variable shape of flocks of birds." *PLoS ONE* 6(8): e22479. <https://doi.org/10.1371/journal.pone.0022479>

[^cavagna2010]: Cavagna et al. 2010. "Scale-free correlations in starling flocks." *Proceedings of the National Academy of Sciences* 107(26): 11865–11870. <https://doi.org/10.1073/pnas.1005766107>

[^bialek2014]: Bialek et al. 2014. "Social interactions dominate speed control in poising natural flocks near criticality." *Proceedings of the National Academy of Sciences* 111(20): 7212–7217. <https://doi.org/10.1073/pnas.1324045111>

[^cavagna2022]: Cavagna et al. 2022. "Marginal speed confinement resolves the conflict between correlation and control in collective behaviour." *Nature Communications* 13(1): 2315. <https://doi.org/10.1038/s41467-022-29883-4>

[^lizarraga2026]: Lizárraga and de Aguiar 2026. "Collective turns in spinless flocks." *Physical Review E* 114(3): 035401. <https://doi.org/10.1103/6976-lcw7>

[^cavagna2015]: Cavagna et al. 2015. "Flocking and Turning: a New Model for Self-organized Collective Motion." *Journal of Statistical Physics* 158(3): 601–627. <https://doi.org/10.1007/s10955-014-1119-3>

[^geiss2022]: Geiß et al. 2022. "Signal propagation and linear response in the delay Vicsek model." *Physical Review E* 106(5): 054612. <https://doi.org/10.1103/PhysRevE.106.054612>

[^attanasi2014]: Attanasi et al. 2014. "Information transfer and behavioural inertia in starling flocks." *Nature Physics* 10(9): 691–696. <https://doi.org/10.1038/nphys3035>

[^carruitero2024]: Carruitero et al. 2024. "Inertial spin model of flocking with position-dependent forces." *Physical Review E* 110(1): 014408. <https://doi.org/10.1103/PhysRevE.110.014408>

[^cavagna2026]: Cavagna et al. 2026. "Spin Waves without Spin Waves: A Case for Soliton Propagation in Starling Flocks." *Physical Review Letters* 137(9): 098301. <https://doi.org/10.1103/sppm-qsnb>

[^dadhichi2020]: Dadhichi et al. 2020. "Nonmutual torques and the unimportance of motility for long-range order in two-dimensional flocks." *Physical Review E* 101(5): 052601. <https://doi.org/10.1103/PhysRevE.101.052601>

[^cavagna2024]: Cavagna et al. 2024. "Discrete Laplacian thermostat for flocks and swarms: the fully conserved Inertial Spin Model." *Journal of Physics A: Mathematical and Theoretical* 57(41): 415002. <https://doi.org/10.1088/1751-8121/ad7ca0>

[^bialek2012]: Bialek et al. 2012. "Statistical mechanics for natural flocks of birds." *Proceedings of the National Academy of Sciences* 109(13): 4786–4791. <https://doi.org/10.1073/pnas.1118633109>

[^mora2016]: Mora et al. 2016. "Local equilibrium in bird flocks." *Nature Physics* 12(12): 1153–1157. <https://doi.org/10.1038/nphys3846>

[^ling2019b]: Ling et al. 2019. "Behavioural plasticity and the transition to order in jackdaw flocks." *Nature Communications* 10(1): 5174. <https://doi.org/10.1038/s41467-019-13281-4>

[^evangelista2017]: Evangelista et al. 2017. "Three-dimensional trajectories and network analyses of group behaviour within chimney swift flocks during approaches to the roost." *Proceedings of the Royal Society B: Biological Sciences* 284(1849): 20162602. <https://doi.org/10.1098/rspb.2016.2602>

[^ling2019c]: Ling et al. 2019. "Local interactions and their group-level consequences in flocking jackdaws." *Proceedings of the Royal Society B: Biological Sciences* 286(1906): 20190865. <https://doi.org/10.1098/rspb.2019.0865>

[^xiao2024]: Xiao et al. 2024. "Perception of motion salience shapes the emergence of collective motions." *Nature Communications* 15(1): 4779. <https://doi.org/10.1038/s41467-024-49151-x>

[^ginelli2010]: Ginelli and Chaté 2010. "Relevance of Metric-Free Interactions in Flocking Phenomena." *Physical Review Letters* 105(16): 168103. <https://doi.org/10.1103/PhysRevLett.105.168103>

[^hemelrijk2015]: Hemelrijk et al. 2015. "What underlies waves of agitation in starling flocks." *Behavioral Ecology and Sociobiology* 69(5): 755–764. <https://doi.org/10.1007/s00265-015-1891-3>

[^procaccini2011]: Procaccini et al. 2011. "Propagating waves in starling, *Sturnus vulgaris*, flocks under predation." *Animal Behaviour* 82(4): 759–765. <https://doi.org/10.1016/j.anbehav.2011.07.006>

[^kinouchi2006]: Kinouchi and Copelli 2006. "Optimal dynamical range of excitable networks at criticality." *Nature Physics* 2(5): 348–351. <https://doi.org/10.1038/nphys289>

[^poel2022]: Poel et al. 2022. "Subcritical escape waves in schooling fish." *Science Advances* 8(25): eabm6385. <https://doi.org/10.1126/sciadv.abm6385>

[^gomeznava2023]: Gómez-Nava et al. 2023. "Fish shoals resemble a stochastic excitable system driven by environmental perturbations." *Nature Physics* 19(5): 663–669. <https://doi.org/10.1038/s41567-022-01916-1>

[^hoetzlein2024]: Hoetzlein 2024. "Flock2: A model for orientation-based social flocking." *Journal of Theoretical Biology* 593: 111880. <https://doi.org/10.1016/j.jtbi.2024.111880>

[^caprini2021]: Caprini and Marini Bettolo Marconi 2021. "Inertial self-propelled particles." *The Journal of Chemical Physics* 154(2): 024902. <https://doi.org/10.1063/5.0030940>

[^jhawar2020]: Jhawar et al. 2020. "Noise-induced schooling of fish." *Nature Physics* 16(4): 488–493. <https://doi.org/10.1038/s41567-020-0787-y>

[^chate2008]: Chaté et al. 2008. "Collective motion of self-propelled particles interacting without cohesion." *Physical Review E* 77(4): 046113. <https://doi.org/10.1103/PhysRevE.77.046113>

[^ferrante2013]: Ferrante et al. 2013. "Elasticity-Based Mechanism for the Collective Motion of Self-Propelled Particles with Springlike Interactions: A Model System for Natural and Artificial Swarms." *Physical Review Letters* 111(26): 268302. <https://doi.org/10.1103/PhysRevLett.111.268302>

[^schilling2021]: Schilling et al. 2021. "Vision-Based Drone Flocking in Outdoor Environments." *IEEE Robotics and Automation Letters* 6(2): 2954–2961. <https://doi.org/10.1109/LRA.2021.3062298>

[^calovi2018]: Calovi et al. 2018. "Disentangling and modeling interactions in fish with burst-and-coast swimming reveal distinct alignment and attraction behaviors." *PLOS Computational Biology* 14(1): e1005933. <https://doi.org/10.1371/journal.pcbi.1005933>

[^pearce2014]: Pearce et al. 2014. "Role of projection in the control of bird flocks." *Proceedings of the National Academy of Sciences* 111(29): 10422–10426. <https://doi.org/10.1073/pnas.1402202111>

[^caprini2023]: Caprini and Löwen 2023. "Flocking without Alignment Interactions in Attractive Active Brownian Particles." *Physical Review Letters* 130(14): 148202. <https://doi.org/10.1103/PhysRevLett.130.148202>

[^berdahl2013]: Berdahl et al. 2013. "Emergent Sensing of Complex Environments by Mobile Animal Groups." *Science* 339(6119): 574–576. <https://doi.org/10.1126/science.1225883>

[^greenberg1978]: Greenberg and Hastings 1978. "Spatial Patterns for Discrete Models of Diffusion in Excitable Media." *SIAM Journal on Applied Mathematics* 34(3): 515–523. <https://doi.org/10.1137/0134040>

[^farkas2002]: Farkas et al. 2002. "Mexican waves in an excitable medium." *Nature* 419(6903): 131–132. <https://doi.org/10.1038/419131a>

[^papadopoulou2026]: Papadopoulou et al. 2026. "A mechanistic understanding of collective escape in starling flocks." *Communications Biology* 9(1): 1055. <https://doi.org/10.1038/s42003-026-10173-4>

[^storms2019]: Storms et al. 2019. "Complex patterns of collective escape in starling flocks under predation." *Behavioral Ecology and Sociobiology* 73(1): 10. <https://doi.org/10.1007/s00265-018-2609-0>

[^torney2018]: Torney et al. 2018. "Inferring the rules of social interaction in migrating caribou." *Philosophical Transactions of the Royal Society B: Biological Sciences* 373(1746): 20170385. <https://doi.org/10.1098/rstb.2017.0385>

[^ferretti2020]: Ferretti et al. 2020. "Building General Langevin Models from Discrete Datasets." *Physical Review X* 10(3): 031018. <https://doi.org/10.1103/PhysRevX.10.031018>

[^gerardos2025]: Gerardos and Ronceray 2025. "Principled Model Selection for Stochastic Dynamics." *Physical Review Letters* 135(16): 167401. <https://doi.org/10.1103/ltdt-hvh7>
