# The Flock in Still Air

*Thermur* sets out to fly a murmuration, so this page flies its flock through air with neither fire nor wind at each size of a sweep and sets each statistic beside what was measured on starling flocks and on an outdoor flock of drones. Every statistic is computed on the flights the pipeline flies, and every norm is declared once in `thermur.metrics` and read from there.

## The Norms

Each norm names the statistic it is set beside, its figure and the spread the study states about it, the flocks it spans, and the study's DOI. Polarization is the length of the mean heading, $`0.96 \pm 0.03`$ across 24 flocks[^cavagna2010]. The speed correlation is the mean over pairs a distance $`r`$ apart of the product of their speed fluctuations about the flock's mean speed, and it first crosses zero at $`0.36\,L`$ across 24 flocks, $`L`$ the largest distance between two birds, so the length over which speeds correlate grows with the flock[^cavagna2010]. Across flocks of 10 to 3,000 starlings the group's mean speed shows no dependence on the number of birds, a Spearman rank correlation of $`-0.13`$[^cavagna2022]. A turn crosses a starling flock at 20 to 40 m/s across 12 flocks[^attanasi2014]. The flock's middle axis over its thinnest measures $`2.8 \pm 0.4`$ and its longest over its thinnest $`5.6 \pm 1.0`$ at 95% confidence across 10 flocks, and the border of a flock is denser than its inside[^ballerini2008b]. An outdoor flock of 30 drones holds its nearest neighbors 12 to 30 m apart[^vasarhelyi2018].

The table is written from `norms.toml`, and `mise render` rewrites it.

<!-- norms -->

| **Statistic** | **Norm** | **Spread** | **Flocks** | **System** | **Source** |
|---|---|---|---|---|---|
| `anisotropy_rank` | 6.5 | ±0.9, standard error | 10 | starlings | [10.1073/pnas.0711437105](https://doi.org/10.1073/pnas.0711437105) |
| `aspect_ratio` | 5.6 | ±1, 95% confidence interval | 10 | starlings | [10.1016/j.anbehav.2008.02.004](https://doi.org/10.1016/j.anbehav.2008.02.004) |
| `border_density` | above 1 | none stated | 10 | starlings | [10.1016/j.anbehav.2008.02.004](https://doi.org/10.1016/j.anbehav.2008.02.004) |
| `middle_aspect_ratio` | 2.8 | ±0.4, 95% confidence interval | 10 | starlings | [10.1016/j.anbehav.2008.02.004](https://doi.org/10.1016/j.anbehav.2008.02.004) |
| `polarization` | 0.96 | ±0.03, standard deviation | 24 | starlings | [10.1073/pnas.1005766107](https://doi.org/10.1073/pnas.1005766107) |
| `spacing_m` | 21 m | ±9, half range | 1 | drones | [10.1126/scirobotics.aat3536](https://doi.org/10.1126/scirobotics.aat3536) |
| `speed_by_size` | -0.13 | none stated | not stated | starlings | [10.1038/s41467-022-29883-4](https://doi.org/10.1038/s41467-022-29883-4) |
| `speed_correlation_ratio` | 0.36 | none stated | 24 | starlings | [10.1073/pnas.1005766107](https://doi.org/10.1073/pnas.1005766107) |
| `wave_speed_m_s` | 30 m/s | ±10, half range | 12 | starlings | [10.1038/nphys3035](https://doi.org/10.1038/nphys3035) |

<!-- /norms -->

## The Sweep

`Sweep` flies each size with its seeds batched together, first over a short pilot flight and then over a run whose length the pilot sets. A run is set to span `spans` of the slower of two relaxation times past the plan's settling, the heading's autocorrelation time and the time over which each drone's nearest neighbors rearrange, the alignment and network relaxation times a starling flock shows[^mora2016]. Since the run past the settling lasts no less than `pilot_s` and no more than `longest_s`, a run held at `pilot_s` spans more than `spans` of them and one held at `longest_s` fewer. Each time is read through [emcee's integrated autocorrelation time](https://emcee.readthedocs.io/en/stable/user/autocorr/), one plus twice the sum of the autocorrelation over the first lags, up to the first lag at least five times that time, which leaves the noise past that window out of the sum. The heading's time reads `integrated_time` over every component of every drone's heading relative to the flock's, and the rearrangement time takes the same window over the share of each drone's neighbors still among them, which is already an autocorrelation. Every size then flies again with its speed slot commanding each drone the cruise speed before flight limits apply. The drone's velocity follows the limited command with a lag, so its actual speed can still vary. This control gives a comparison for the flock's speed correlation[^cavagna2010]. The table is written from `Sweep`, and `mise render` rewrites it.

<!-- sweep -->

| **Field** | **Default** | **Bound** | **Holds** |
|---|---|---|---|
| `longest_s` | `600.0` | above 0 | The longest run past the settling a size flies, in seconds, which holds the sweep's wall time and the frames a size keeps in memory bounded |
| `pilot_s` | `120.0` | above 0 | The length of the pilot flight each size's relaxation times are read from, and the shortest run past the settling a size flies, in seconds |
| `pilot_seeds` | `2` | at least 1 | The launches each size's pilot flight flies |
| `seeds` | `10` | at least 1 | The launches each size flies together under `vmap` |
| `sizes` | `[10, 30, 100, 300, 1000, 3000]` |  | The flock sizes, about evenly spaced on a logarithmic axis |
| `spans` | `10.0` | above 0 | The relaxation times a run spans past the settling |

<!-- /sweep -->

Each statistic is measured on the drones' velocities through the air, which still air leaves equal to their velocities over the ground. The speed correlation sums the products of each pair's fluctuations within each of 32 bins across the flock's extent through a weighted `KDTree.count_neighbors`, divides by the pairs in each bin and by the variance of the fluctuations, and reads the zero between the two bins about it, averaged over settled frames the plan's `shape_every_s` apart, a second by default. The shape reads the axes of the flock's gyration tensor, a stand-in for the axes the source measures from the border of each flock[^ballerini2008b]. The border is that of an α-shape over the flock's `Delaunay` triangulation, keeping each tetrahedron whose circumscribed sphere is narrower than three launch spacings, the hop under which two drones fly in one group, and the density at each drone is the inverse cube of its nearest-neighbor distance, the inside counting only drones a kept tetrahedron reaches. The source names no α, so the border, and with it the density ratio, moves with that choice.

The turning wave follows the source's method[^attanasi2014]. Within the frames where the flock's mean heading turns fastest, each pair's delay is the lag maximizing the normalized cross-correlation of their radial accelerations, each drone ranks by how many drones it leads less how many lead it, and its turning time is the mean, over each drone ranked ahead, of that drone's time plus the pair's delay. The distance the turn has crossed is the cube root of the drones turned over the flock's density inside its α-shape, and its speed is the slope of that distance against the turning time over the first half of the ranks of the drones the shape reaches. The radio's connectivity is the share of the flock in its largest group, two drones joined wherever they fly within the radio's range. The run summary below names the settling, the spans, the neighbors, the radio's range, and the launch spacing the sweep flew under.

## The Run

The run summary below is written from the measured sweep, and `mise render` rewrites it.

<!-- run -->

The figures and the table below come from one run of `thermur fly sweep` at sizes of 10, 30, 100, 300, 1,000, and 3,000 drones, 10 seeds each, beside the same seeds flown again with the speed slot commanding each drone the cruise speed. Each pilot lasted 120 s over 2 seeds. Every pilot seed contributed to both relaxation times. Each size flew a run of 620 s, the first 20 s of it settling, which the 600 s cap holds below 10 of the slower relaxation time the pilot read at every size. By the pilot's reading, the settled run spans 3.8 of it at 10 drones, 5.4 at 30, 7.1 at 100, 8.2 at 300, 9.4 at 1,000, and 9.5 at 3,000, while by the rearrangement time the run itself reads, it spans 1.5, 1.9, 2.7, 4.1, 6.6, and 7.9. Each run was set to span 10 of the slower relaxation time past the settling. The rearrangement time and the anisotropy read each drone's 7 nearest neighbors, the radio joins two drones within 50 m of each other in one group, and the border keeps each tetrahedron narrower than 3 launch spacings of 15 m, 45 m. The flocking means include all 10 seeds at every size except border density at 10 drones (2) and turning wave speed at 10 drones (9). The sweep did not record how many seeds contributed to each fixed-speed control mean.

<!-- Sweep SHA-256 67ff2760ae4ac7289bf85b39e9a11ccb64725ea8e3c7936831b5556fa86aa334 -->

<!-- /run -->

Each statistic over its norm, by flock size, sets the flock beside the starlings in one unit, so 1.00 is the norm's own figure and the density ratio, whose norm is any value above 1, stands as measured. The table is written from the measured sweep, and `mise render` rewrites it.

<!-- scaling -->

| **Statistic** | **10** | **30** | **100** | **300** | **1,000** | **3,000** |
|---|---|---|---|---|---|---|
| `polarization` | 0.89 | 0.87 | 0.80 | 0.73 | 0.79 | 0.76 |
| `speed_correlation_ratio` | 0.72 | 0.49 | 0.36 | 0.35 | 0.38 | 0.41 |
| `aspect_ratio` | 7.95 | 6.34 | 6.56 | 6.67 | 4.88 | 4.24 |
| `middle_aspect_ratio` | 2.30 | 3.05 | 3.31 | 3.79 | 2.97 | 2.66 |
| `wave_speed_m_s` | 0.16 | 0.23 | 0.50 | 1.27 | 1.70 | 2.59 |
| `spacing_m` | 4.72 | 2.22 | 1.05 | 0.68 | 0.54 | 0.42 |
| `border_density` | 1.06 | 1.81 | 0.59 | 0.51 | 0.45 | 0.26 |

<!-- /scaling -->

## Where the Neighbors Fly

Starlings have fewer near neighbors along the direction of flight than across it[^ballerini2008a]. At each neighbor rank, $`\gamma(n)`$ measures how closely the direction with the fewest neighbors follows the motion of the flock. A value of $`1/3`$ is the average for directions with no preferred axis. In ten starling flocks the factor starts above that level. A line fitted to its decline crosses one third at rank $`6.5 \pm 0.9`$, where 0.9 is the standard error[^ballerini2008a].

For each seed, *Thermur* takes the largest group at each settled frame the plan's `shape_every_s` apart, one second by default. A drone counts at a rank only if its neighbor lies closer than the nearest face of the group's α-shape. In axes moving with the group, each counted direction contributes the outer product of its unit vector with itself. The factor is the squared projection of the direction of flight onto the eigenvector of the smallest eigenvalue of the pooled matrix. The uniform null draws the same number of points inside the same border and applies the same distance test.

Each reading gives the mean and its standard error, with the number of contributing seeds in parentheses. With only one seed the standard error is unavailable. An unread rank has no contributing seeds. The first crossing interpolates between consecutive ranks where the mean falls to a third, before rounding. A missing crossing can mean that the first rank already lies at or below a third, that a rank is unread, or that the mean stays above a third. A mean above a third alone gives no test of significance against the uniform null.

After `thermur fly sweep`, `mise measure <run>` writes the rank readings from that run and `mise render` updates this section.

<!-- anisotropy -->

This sweep did not record neighbor directions by rank. It cannot show whether the flock has the anisotropy measured in starlings.

<!-- /anisotropy -->

## What the Flock Does

`mise measure` and the site suite's snapshot cases redraw each figure below from the run, the flock in a solid line, its control dashed, each bar a standard error across seeds, and the norm a gray band across its spread or a dotted line where it states none, the vertical axis logarithmic wherever the bars and the norm together span more than a decade. Each paragraph beneath a figure is written from the measured sweep, and `mise render` rewrites it.

![Polarization by flock size](../figures/polarization_by_size.svg)

<!-- alignment -->

The flock holds a polarization of 0.86 at 10 drones and falls to 0.73 at 3,000, below the starlings' $`0.96 \pm 0.03`$ at every size. The control falls to 0.66, so commanding every drone the cruise speed changes how well the flock aligns by at most 0.09.

<!-- /alignment -->

The sweep's speed correlation length is drawn from the same run.

![Speed correlation length by flock size](../figures/speed_correlation_ratio_by_size.svg)

<!-- correlation -->

The length over which speeds correlate reads 0.26 at 10 drones, 0.18 at 30, and 0.13 to 0.15 of the extent from 100 drones up, below the starlings' $`0.36`$ at every size, with a slope against size on logarithmic axes of $`-0.07 \pm 0.02`$. The control, whose speed slot commands every drone the cruise speed, reads 0.03 to 0.08 up to 1,000 drones and 0.11 at 3,000, leaving the flock's share 0.04 above the control at the largest size.

<!-- /correlation -->

The group speed is drawn from the same run.

![Group speed by flock size](../figures/group_speed_m_s_by_size.svg)

<!-- group_speed -->

The flock's mean speed falls from 9.43 m/s at 10 drones to 8.45 m/s at 3,000, a Spearman rank correlation with size of $`-0.94`$ across the 60 flights, where starlings show none, at $`-0.13`$[^cavagna2022]. Its speed falls in rank with its size where a starling flock's does not, though a rank correlation reads the order of the speeds rather than their range, so it does not show how far the speed strays, and the sweep does not measure why.

<!-- /group_speed -->

The turning wave is drawn from the same run.

![Turning wave speed by flock size](../figures/wave_speed_m_s_by_size.svg)

<!-- turning_wave -->

The crossing speed rises from 5 m/s at 10 drones to 78 m/s at 3,000, a slope of $`0.56 \pm 0.03`$, and sits within the starlings' 20 to 40 m/s at 300 drones. The control reads the same speeds within their standard errors at 10, 100, 300, and 1,000 drones, while reading 4 m/s at 30 and 59 m/s at 3,000, so this estimator here reads how the flock's extent grows against the times its drones turn rather than a turn handed from drone to drone through speed, and it says nothing yet on information transfer.

<!-- /turning_wave -->

The shape comes from the same run.

![Aspect ratio by flock size](../figures/aspect_ratio_by_size.svg)

![Middle aspect ratio by flock size](../figures/middle_aspect_ratio_by_size.svg)

<!-- shape -->

The flock is longer than a starling flock, its longest axis 24 to 45 times its thinnest against the starlings' 5.6, while its middle axis over its thinnest, 6.4 to 10.6, stands at 2.3 to 3.8 times the starlings' 2.8. Both read the gyration tensor rather than the border the source measures, which weighs a long tail of drones more heavily.

<!-- /shape -->

The spacing and the border come from the same run.

![Spacing by flock size](../figures/spacing_m_by_size.svg)

![Border density by flock size](../figures/border_density_by_size.svg)

<!-- spacing -->

The nearest-neighbor distance falls from 99 m at 10 drones to 9 m at 3,000, inside the outdoor drone flock's 12 to 30 m at 100 and 300 drones. At 10 drones, where neighbors sit 99 m apart against the α-shape's 45 m, the border reads $`1.06 \pm 0.59`$ across 2 of the 10 seeds, within two standard errors of an even density, a reading of the α rather than of the flock. At 30 drones, where neighbors sit 47 m apart against the α-shape's 45 m, the border reads $`1.81 \pm 0.62`$ across all 10 seeds, within two standard errors of an even density. At 100, 300, 1,000, and 3,000 drones, where neighbors sit within the α-shape's 45 m, the border reads 0.59, 0.51, 0.45, and 0.26, each below an even density by more than 4 standard errors, so the core is denser than the border rather than the denser border of a starling flock.

<!-- /spacing -->

The radio's connectivity comes from the same run.

![Radio connectivity by flock size](../figures/connected_by_size.svg)

<!-- connectivity -->

The largest radio group holds 0.41 to 0.78 of the flock across sizes, least at 300 drones and most at 1,000. The control's holds 0.95 and 0.98 at 1,000 and 3,000 drones, so the speed slot spreads a large flock into several radio groups rather than keeping it in one.

<!-- /connectivity -->

## Whether the Flock Sits Near a Critical Point

The starling studies read a correlation length growing with the flock and a speed held in a narrow band as a sign that the flock is poised near a critical point, where a small push reaches every bird[^cavagna2010][^bialek2014][^cavagna2022]. The reading below is written from the measured sweep, and `mise render` rewrites it.

<!-- criticality -->

The length over which speeds correlate holds 0.13 to 0.15 of the extent from 100 drones up, under half the starlings' $`0.36`$, and the control's own share reads 0.04 below the flock's at the largest size. The group speed falls with size, at a rank correlation of $`-0.94`$, where a starling flock's holds. So the sweep does not show the flock near a critical point, and the polarization below the starlings' at every size points to a flock less ordered than a starling flock.

<!-- /criticality -->

## What the Sweep Cannot Show

The reach of the sweep below is written from the measured sweep, and `mise render` rewrites it.

<!-- sweep_limits -->

The sweep's sizes stop at 3,000 drones and its seeds at 10 a size, so a trend past 3,000 or a spread across launches wider than 10 seeds show is outside what it measured.

<!-- /sweep_limits -->

- It flies one composite at one setting of each slot, so it cannot say whether another setting of any slot brings the flock nearer a critical point, which only a sweep across the slots' settings would show
- It measures no susceptibility or response to a push, the direct test of a critical point the starling studies infer from correlations
- Its turns are the flock's own, with no predator or threat, so they are not the startled turns the wave speed norm measures
- Its shape reads the gyration tensor's axes in place of the border's, and its border an α at three launch spacings, so both ratios move with those choices

[^cavagna2010]: Cavagna et al. 2010. "Scale-free correlations in starling flocks." *Proceedings of the National Academy of Sciences* 107(26): 11865–11870. <https://doi.org/10.1073/pnas.1005766107>

[^cavagna2022]: Cavagna et al. 2022. "Marginal speed confinement resolves the conflict between correlation and control in collective behaviour." *Nature Communications* 13(1): 2315. <https://doi.org/10.1038/s41467-022-29883-4>

[^attanasi2014]: Attanasi et al. 2014. "Information transfer and behavioural inertia in starling flocks." *Nature Physics* 10(9): 691–696. <https://doi.org/10.1038/nphys3035>

[^ballerini2008b]: Ballerini et al. 2008. "Empirical investigation of starling flocks: a benchmark study in collective animal behaviour." *Animal Behaviour* 76(1): 201–215. <https://doi.org/10.1016/j.anbehav.2008.02.004>

[^vasarhelyi2018]: Vásárhelyi et al. 2018. "Optimized flocking of autonomous drones in confined environments." *Science Robotics* 3(20): eaat3536. <https://doi.org/10.1126/scirobotics.aat3536>

[^mora2016]: Mora et al. 2016. "Local equilibrium in bird flocks." *Nature Physics* 12(12): 1153–1157. <https://doi.org/10.1038/nphys3846>

[^ballerini2008a]: Ballerini et al. 2008. "Interaction ruling animal collective behavior depends on topological rather than metric distance: Evidence from a field study." *Proceedings of the National Academy of Sciences* 105(4): 1232–1237. <https://doi.org/10.1073/pnas.0711437105>

[^bialek2014]: Bialek et al. 2014. "Social interactions dominate speed control in poising natural flocks near criticality." *Proceedings of the National Academy of Sciences* 111(20): 7212–7217. <https://doi.org/10.1073/pnas.1324045111>
