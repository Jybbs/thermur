# The Calibration

This page records the fitted parameter values and the held-out measurements from one run of the calibration described on [The Calibration Fit](../methods/fit.md), whether or not the fit passes the held-out test.

## Full Fit

One run of `thermur fly calibration` at `seed = 0` flew 144 candidates (9 vectorized batches across 8 generations, `popsize = 4`, 100 drones, 4 seeds, 120 s per flight, $`n_c = 7`$) in 865 s wall time (1,681 s CPU time), reaching an objective of 0.0115 norm spreads.

### Fitted Values

Each fitted parameter sits beside its hand-chosen default and its declared search bounds, all at a starling's scale.

| **Field** | **Default** | **Fitted** | **Bounds** |
|---|---|---|---|
| `cohesion.weight_m_s2` | `12.5` | `36.8697` | `[0.0, 50.0]` |
| `coupling.coupling_per_s` | `0.904` | `8.5859` | `[0.0, 10.0]` |
| `noise.amplitude` | `2.455` | `6.6826` | `[0.0, 10.0]` |
| `speed.relaxation_s` | `1.0` | `4.0766` | `(0.0, 10.0]` |

At the calibration flock size of 100 drones over 4 seeds, the fitted composite matched both target norms:

| **Target** | **Fitted Mean ± SE** | **Norm** |
|---|---|---|
| `polarization` | `0.9601 ± 0.0110` | $`0.96 \pm 0.03`$[^cavagna2010] |
| `spacing_m` | `20.87 ± 3.35 m` | $`21 \pm 9`$ m[^vasarhelyi2018] |

### Held-Out Results

The fitted composite then flew 4 seeds at each of 30, 100, 300, and 1,000 drones for 120 s in still air with $`n_c = 7`$ (16 flights total, every seed yielding finite values for every statistic).

| **Flock Size** | **Extent $`L`$ (m)** | **Correlation Zero $`\xi_{\mathrm{sp}}`$ (m)** | **Ratio $`\xi_{\mathrm{sp}} / L`$** | **Border Density** | **Polarization** | **Spacing (m)** |
|---|---|---|---|---|---|---|
| 30 | `447.61 ± 102.02` | `96.79 ± 24.06` | `0.2109 ± 0.0131` | `1.65 ± 0.35` | `0.9642 ± 0.0124` | `26.49 ± 7.10` |
| 100 | `769.95 ± 111.95` | `121.88 ± 7.45` | `0.1694 ± 0.0264` | `1.54 ± 0.39` | `0.9601 ± 0.0110` | `20.87 ± 3.35` |
| 300 | `1013.79 ± 62.62` | `179.41 ± 7.24` | `0.1795 ± 0.0153` | `0.52 ± 0.12` | `0.9387 ± 0.0081` | `13.48 ± 0.76` |
| 1,000 | `1534.16 ± 69.53` | `211.91 ± 4.99` | `0.1388 ± 0.0062` | `1.30 ± 0.71` | `0.9105 ± 0.0044` | `11.00 ± 0.11` |

- **Speed correlation slope against extent** (`linregress`, $`n = 16`$ flights): slope $`0.108 \pm 0.014`$, 95% confidence interval $`[0.079, 0.138]`$, below the starling norm of $`0.36`$[^cavagna2010][^cavagna2022] — **failed**
- **Border denser than the center** (`border_density` above 1 across sizes): overall mean $`1.25 \pm 0.23`$, above 1 at 30, 100, and 1,000 drones (with wide spread at 1,000) and $`0.52 \pm 0.12`$ at 300 drones, where the core is denser than the border[^ballerini2008b] — **failed**

### Verdict

**Rejected.** Neither held-out criterion passed, so the fitted values were not written as component defaults and the results pages remain on the baseline composite.

## Reduced Fit

One run of `thermur fly reduced_calibration` at `seed = 0` (48 candidates in 4 vectorized batches across 3 generations, `popsize = 3`, 30 drones, 2 seeds, 120 s per flight, $`n_c = 7`$, checked across 30, 100, and 300 drones over 2 seeds) finished in 89 s wall time (168 s CPU time) at an objective of 0.0280 norm spreads.

| **Field** | **Default** | **Fitted** |
|---|---|---|
| `cohesion.weight_m_s2` | `12.5` | `5.5831` |
| `coupling.coupling_per_s` | `0.904` | `4.2806` |
| `noise.amplitude` | `2.455` | `1.3541` |
| `speed.relaxation_s` | `1.0` | `2.8002` |

At 30 drones over 2 seeds, the reduced fit reached `polarization = 0.9611 ± 0.0307` and `spacing_m = 21.09 ± 10.74 m`. On its 6 held-out flights across 30, 100, and 300 drones, the `linregress` slope was $`0.118 \pm 0.023`$ (95% confidence interval $`[0.054, 0.181]`$, missing $`0.36`$) and `border_density` read `0.50`, `0.29`, and `0.29` (mean $`0.36 \pm 0.07`$, below 1 at every size) — **rejected**.

[^cavagna2010]: Cavagna et al. 2010. "Scale-free correlations in starling flocks." *Proceedings of the National Academy of Sciences* 107(26): 11865–11870. <https://doi.org/10.1073/pnas.1005766107>

[^vasarhelyi2018]: Vásárhelyi et al. 2018. "Optimized flocking of autonomous drones in confined environments." *Science Robotics* 3(20): eaat3536. <https://doi.org/10.1126/scirobotics.aat3536>

[^cavagna2022]: Cavagna et al. 2022. "Marginal speed confinement resolves the conflict between correlation and control in collective behaviour." *Nature Communications* 13(1): 2315. <https://doi.org/10.1038/s41467-022-29883-4>

[^ballerini2008b]: Ballerini et al. 2008. "Empirical investigation of starling flocks: a benchmark study in collective animal behaviour." *Animal Behaviour* 76(1): 201–215. <https://doi.org/10.1016/j.anbehav.2008.02.004>
