# The Calibration

This page records the fitted parameter values and the held-out measurements from one run of the calibration described on [The Calibration Fit](../methods/fit.md), whether or not the fit passes the held-out test.

## Full Fit

One run of `thermur fly calibration` at `seed = 0` flew 144 candidates (9 vectorized batches across 8 generations, `popsize = 4`, 100 drones, 4 seeds, 120 s per flight, $`n_c = 7`$) in 1,469 s wall time (2,462 s CPU time), reaching an objective of 0.3215 norm spreads.

### Fitted Values

Each fitted parameter sits beside its default and its declared search bounds, all at a starling's scale.

| **Field** | **Default** | **Fitted** | **Bounds** |
|---|---|---|---|
| `cohesion.weight_m_s2` | `12.5` | `12.1408` | `[0.0, 50.0]` |
| `coupling.coupling_per_s` | `0.904` | `9.6152` | `[0.0, 10.0]` |
| `noise.amplitude` | `2.455` | `2.3061` | `[0.0, 10.0]` |
| `speed.relaxation_s` | `1.0` | `2.3118` | `(0.0, 10.0]` |

The search ran all 8 generations it was allowed. At the calibration flock size of 100 drones over 4 seeds, the fitted composite came within one norm spread of both targets, below each norm's figure:

| **Target** | **Fitted Mean ± SE** | **Norm** |
|---|---|---|
| `polarization` | `0.9479 ± 0.0037` | $`0.96 \pm 0.03`$[^cavagna2010] |
| `spacing_m` | `19.10 ± 1.14 m` | $`21 \pm 9`$ m[^vasarhelyi2018] |

At 300 and 1,000 drones the composite's polarization falls more than two spreads below the norm, and at 1,000 drones its spacing falls below the norm's 12 to 30 m.

### Held-Out Results

The fitted composite then flew 4 seeds at each of 30, 100, 300, and 1,000 drones for 120 s in still air with $`n_c = 7`$ (16 flights total, every seed yielding finite values for each statistic in the table below).

| **Flock Size** | **Extent $`L`$ (m)** | **Correlation Zero $`\xi_{\mathrm{sp}}`$ (m)** | **Ratio $`\xi_{\mathrm{sp}} / L`$** | **Border Density** | **Polarization** | **Spacing (m)** |
|---|---|---|---|---|---|---|
| 30 | `287.14 ± 51.49` | `87.11 ± 10.25` | `0.3160 ± 0.0267` | `0.43 ± 0.13` | `0.9686 ± 0.0137` | `18.07 ± 3.74` |
| 100 | `605.96 ± 51.76` | `107.86 ± 4.53` | `0.1845 ± 0.0255` | `0.48 ± 0.14` | `0.9479 ± 0.0037` | `19.10 ± 1.14` |
| 300 | `859.72 ± 53.40` | `166.82 ± 5.78` | `0.1971 ± 0.0177` | `0.18 ± 0.05` | `0.8879 ± 0.0032` | `13.99 ± 0.32` |
| 1,000 | `1216.53 ± 29.46` | `227.37 ± 5.59` | `0.1870 ± 0.0035` | `0.07 ± 0.03` | `0.7973 ± 0.0054` | `11.34 ± 0.28` |

- **Speed correlation slope against extent** (`linregress`, $`n = 16`$ flights): slope $`0.150 \pm 0.015`$, 95% confidence interval $`[0.118, 0.182]`$, below the starling norm of $`0.36`$[^cavagna2010][^cavagna2022], so the check **failed**
- **Border denser than the center** (`border_density` above 1 across sizes, as in starling flocks[^ballerini2008b]): overall mean $`0.29 \pm 0.06`$, below 1 at 30, 100, 300, and 1,000 drones, so the core is denser than the border at every size and the check **failed**

### Verdict

**Rejected.** Neither held-out criterion passed, so the component defaults stay as they were and no other results page was regenerated.

## Reduced Fit

One run of `thermur fly reduced_calibration` at `seed = 0` (48 candidates in 4 vectorized batches across 3 generations, `popsize = 3`, 30 drones, 2 seeds, 120 s per flight, $`n_c = 7`$, checked across 30, 100, and 300 drones over 2 seeds) finished in 165 s wall time (271 s CPU time) at an objective of 0.2010 norm spreads.

| **Field** | **Default** | **Fitted** |
|---|---|---|
| `cohesion.weight_m_s2` | `12.5` | `16.0725` |
| `coupling.coupling_per_s` | `0.904` | `2.4459` |
| `noise.amplitude` | `2.455` | `4.7255` |
| `speed.relaxation_s` | `1.0` | `8.6149` |

At 30 drones over 2 seeds, the reduced fit reached `polarization = 0.9577 ± 0.0079` and `spacing_m = 18.54 ± 8.31 m`. On its 6 held-out flights across 30, 100, and 300 drones, the `linregress` slope was $`0.089 \pm 0.028`$ (95% confidence interval $`[0.010, 0.167]`$, missing $`0.36`$) and `border_density` read `0.64`, `0.30`, and `0.43` (mean $`0.46 \pm 0.12`$, below 1 at every size), so the reduced fit was **rejected**.

[^cavagna2010]: Cavagna et al. 2010. "Scale-free correlations in starling flocks." *Proceedings of the National Academy of Sciences* 107(26): 11865–11870. <https://doi.org/10.1073/pnas.1005766107>

[^vasarhelyi2018]: Vásárhelyi et al. 2018. "Optimized flocking of autonomous drones in confined environments." *Science Robotics* 3(20): eaat3536. <https://doi.org/10.1126/scirobotics.aat3536>

[^cavagna2022]: Cavagna et al. 2022. "Marginal speed confinement resolves the conflict between correlation and control in collective behaviour." *Nature Communications* 13(1): 2315. <https://doi.org/10.1038/s41467-022-29883-4>

[^ballerini2008b]: Ballerini et al. 2008. "Empirical investigation of starling flocks: a benchmark study in collective animal behaviour." *Animal Behaviour* 76(1): 201–215. <https://doi.org/10.1016/j.anbehav.2008.02.004>
