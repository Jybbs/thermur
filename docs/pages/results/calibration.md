# The Calibration

The [calibration fit](../methods/fit.md) produced these values at seed `0`. Each flight lasted 120 seconds with seven neighbors. The full fit used four launches at 100 drones, and the reduced fit used two launches at 30 drones.

## Fitted Values

| **Field** | **Full Fit** | **Reduced Fit** |
|---|---|---|
| `cohesion.weight_m_s2` | `12.1408` | `16.0725` |
| `coupling.coupling_per_s` | `9.6152` | `2.4459` |
| `noise.amplitude` | `2.3061` | `4.7255` |
| `speed.relaxation_s` | `2.3118` | `8.6149` |

## Full Fit

The full fit failed both held-out checks, so the component defaults remain unchanged. The table gives the mean and standard error across four launches at each size. The spacing difference is the interior mean minus the border mean.

| **Drones** | **Extent (m)** | **Speed Correlation Zero (m)** | **Spacing Difference (m)** |
|---|---|---|---|
| 30 | `287.14 ± 51.49` | `86.70 ± 10.57` | `−5.69 ± 0.86` |
| 100 | `605.96 ± 51.76` | `105.12 ± 4.52` | `−4.84 ± 0.39` |
| 300 | `859.73 ± 53.40` | `163.95 ± 5.06` | `−5.76 ± 0.37` |
| 1,000 | `1216.53 ± 29.46` | `226.02 ± 5.04` | `−6.73 ± 0.21` |

Across the sixteen flights, the slope of the speed correlation zero against extent was $`0.1488 \pm 0.0152`$, whose 95% confidence interval $`[0.1162, 0.1813]`$ fell below the starling slope of $`0.36`$[^cavagna2010], and nearest neighbors were closer in the interior than on the border at every size, reversing the pattern in starling flocks[^ballerini2008b].

## Reduced Fit

The reduced fit failed both held-out checks. The table gives the mean and standard error across two launches at each size. The spacing difference is the interior mean minus the border mean.

| **Drones** | **Extent (m)** | **Speed Correlation Zero (m)** | **Spacing Difference (m)** |
|---|---|---|---|
| 30 | `285.10 ± 103.96` | `69.67 ± 29.63` | `−3.71 ± 0.75` |
| 100 | `826.30 ± 0.73` | `101.94 ± 16.26` | `−3.08 ± 0.80` |
| 300 | `1062.43 ± 83.56` | `130.48 ± 11.10` | `−4.80 ± 0.97` |

Across the six flights, the slope of the speed correlation zero against extent was $`0.0830 \pm 0.0245`$. The 95% confidence interval $`[0.0150, 0.1510]`$ fell below the starling slope of $`0.36`$[^cavagna2010]. At every size, nearest neighbors were closer in the interior than on the border, reversing the pattern in starling flocks[^ballerini2008b].

[^cavagna2010]: Cavagna et al. 2010. "Scale-free correlations in starling flocks." *Proceedings of the National Academy of Sciences* 107(26): 11865–11870. <https://doi.org/10.1073/pnas.1005766107>

[^ballerini2008b]: Ballerini et al. 2008. "Empirical investigation of starling flocks: a benchmark study in collective animal behaviour." *Animal Behaviour* 76(1): 201–215. <https://doi.org/10.1016/j.anbehav.2008.02.004>
