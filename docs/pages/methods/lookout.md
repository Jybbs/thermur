# The Lookout

The Lookout plays a flight of *Thermur*'s composite. A murmuration runs to thousands of birds, a mean of 30,082 across more than 3,000 counted flocks[^goodenough2017]. The rail beneath the flight sets the flock from 20 drones to 5,000 on a log scale, with its default of 1,000 marked beneath it. The drawing opens with 300 drones. The *Fire* capsule on the Plume Bench sets a fire beneath the flock, on to begin with. Changing the flock size, pressing *Fire*, or pressing *Replay* starts the flight again from the same seed.

The flock flies the same with the fire set or not, since the composite reads no heat from the air. *Twin* shows a blue copy of the flight in clear air. The two flocks overlap, so *Apart*, the mean distance between corresponding drones, reads zero meters. *Order* measures the length of the mean heading, from zero for headings that cancel to one for a flock flying as one. The blue tick and *Clr* give the twin's order.

Drag the diamond or move the sliders to set the plume's height, breadth, and lean. With the fire on, the flight plays on as the plume changes. With the fire off, moving a slider or pressing the plane sets the fire and starts the flight again. The *Updrafts* key shows the arrows drawn up that flame, on to begin with. They illustrate rising air and carry no wind into the flight.

*Heat* estimates the fire's heat release rate in megawatts. The Lookout takes the plume height to be where the air along its center is 1 K warmer than its surroundings. It uses McCaffrey's measured relation between height, heat release, and temperature rise[^mccaffrey1979] to infer the rate and estimate the rise at each drone. The model follows the plume's lean and assumes a Gaussian temperature profile, with half the centerline rise at the drawn radius. *Peak ΔT* gives the largest current rise among the drones. *Heated* counts the share at or above 1 K, shown in warm colors. These are illustrative estimates extrapolated from laboratory fires. The 1 K threshold defines the display and has no bearing on safety.

The drawing shows the flock from the side, with east across and height up. The grid counts meters from the hearth beneath the roost's center. The page flies the TypeScript copy of the composite, first showing the flock 4.6 seconds after launch. *Neighbors* draws lines from one drone to the flockmates it steers by. The speeds play the flight at its own pace, twice as fast, or four times as fast. `thermur watch` opens the same drawing in a browser, with the flight the package computes through its graph. The package serves the same frames for both flocks and names no neighbors, so the lines are unavailable there.

<!-- lookout -->

[^goodenough2017]: Goodenough et al. 2017. "Birds of a feather flock together: Insights into starling murmuration behaviour revealed using citizen science." *PLOS ONE* 12(6): e0179277. <https://doi.org/10.1371/journal.pone.0179277>

[^mccaffrey1979]: McCaffrey 1979. "Purely Buoyant Diffusion Flames: Some Experimental Results." NBSIR 79-1910. <https://doi.org/10.6028/NBS.IR.79-1910>
