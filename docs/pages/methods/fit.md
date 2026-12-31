# The Calibration Fit

Every parameter of the composite begins at a value taken from a starling study or set by hand. Calibration fits four component parameters to two measured norms in still air and then checks the fitted composite against two statistics the search never saw across flock sizes, so agreement on the held-out statistics is a prediction rather than an artifact of fitting.

The search runs without gradients. Differentiating through a long noisy trajectory multiplies the Jacobians of every step, so small changes grow exponentially along the run and gradients through a chaotic simulation diverge[^metz2021].

## Fitted Parameters

`Calibration` fits four parameters of the default composite, one from each of the cohesion, coupling, noise, and speed slots, while holding the topological neighbor count fixed at $`n_c = 7`$[^ballerini2008a]:

- `cohesion.weight_m_s2`, the pull of a drone at centrality one (`Centered`), bounded between 0 and 50 m/s² at a starling's scale
- `coupling.coupling_per_s`, the alignment rate per neighbor (`Constant`), bounded between 0 and 10 s⁻¹ at a starling's scale
- `noise.amplitude`, the amplitude of the Brownian command increments (`Zig`), bounded between 0 and 10 m/s per root second at a starling's scale
- `speed.relaxation_s`, the relaxation time toward the cruise speed (`Cruise`), bounded above 0 and at most 10 s at a starling's scale

Each bound is read directly from the field's declaration on its component in `thermur.controller.components`, so the schema, the command-line flags, and the search share one source of bounds.

## Targets

The search flies candidates in still air at one flock size ($`N = 100`$ drones in the full fit, $`N = 30`$ in the reduced fit) over `duration_s` seconds and minimizes the root-mean-square normalized departure from two norms declared in `norms.toml`:

- `polarization`: $`0.96 \pm 0.03`$ across 24 starling flocks[^cavagna2010], averaged over the settled frames past `settled_s`
- `spacing_m`: $`21 \pm 9`$ m (12 to 30 m) measured on an outdoor flock of 30 drones[^vasarhelyi2018], averaged over each drone's nearest-neighbor distance across the last ten frames

For a candidate whose mean over seeds on target $`k`$ is $`\bar{m}_k`$ beside a norm figure $`\mu_k`$ and spread $`\sigma_k`$, the objective is

```math
J(\theta) = \sqrt{\frac{1}{|T|} \sum_{k \in T} \left(\frac{\bar{m}_k(\theta) - \mu_k}{\sigma_k}\right)^2}
```

Any candidate that violates a strict field bound, exceeds the integrator stability limit in `Settings.confined`, or produces a non-finite target scores $`\infty`$. At the generation limit, the fit uses the best finite score. If no candidate reaches a finite score, the search stops without a fit or a held-out verdict.

## The Search

`Calibration.searched` runs SciPy's [`differential_evolution`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.differential_evolution.html) with:

- `polish=False`, so no gradient-based local optimizer refines the final point
- `vectorized=True` beside `updating="deferred"`, so each generation evaluates every candidate across all seeds in a single compiled JAX `vmap`
- `rng` from `numpy.random.default_rng`, seeded from `settings.plan.seed` with a separate stream for negative seeds
- `bounds` read from each fitted field's declared lower and upper bounds

The table is written from `Calibration`, and `mise render` rewrites it.

<!-- calibration -->

| **Field** | **Default** | **Bound** | **Holds** |
|---|---|---|---|
| `confidence` | `0.95` | above 0 and below 1 | The confidence level of the `linregress` interval on the slope of the speed correlation's zero against the flock's extent |
| `drones` | `100` | at least 1 | The flock size each candidate flies at during the search, in drones |
| `duration_s` | `120.0` | above 0 | The length of each candidate's flight during the search, and of each held-out flight, in seconds |
| `fields` | `['cohesion.weight_m_s2', 'coupling.coupling_per_s', 'noise.amplitude', 'speed.relaxation_s']` |  | The component parameters the search fits, each named as `<slot>.<field>` |
| `generations` | `8` | at least 1 | The greatest number of generations `differential_evolution` runs |
| `held_out` | `['spacing_difference_m', 'speed_correlation_m']` |  | The statistics held out of the search and checked on the fitted composite |
| `held_out_seeds` | `4` | at least 1 | The launches each held-out size flies together under `vmap` |
| `held_out_sizes` | `[30, 100, 300, 1000]` |  | The flock sizes the held-out statistics are measured across |
| `neighbors` | `7` | at least 1 | The topological neighbors each drone senses during the search and the held-out flights, held at the starling count |
| `population` | `4` | at least 1 | The population multiplier `differential_evolution` takes as `popsize`, flying `population * len(fields)` candidates, and never fewer than five, in one `vmap` per generation |
| `seeds` | `4` | at least 1 | The launches each candidate flies together under `vmap` during the search |
| `targets` | `['polarization', 'spacing_m']` |  | The norms the search minimizes the root-mean-square normalized departure from |
| `tolerance` | `0.01` | above 0 | The relative tolerance on the population's objective spread at which `differential_evolution` stops early |

<!-- /calibration -->

## The Held-Out Test

After the search, the fitted composite flies in still air at each of the `held_out_sizes` with $`n_c = 7`$. The two held-out statistics never enter the objective. The fit and the checks share the same launch seeds at the fit size.

Across starling flocks, the first zero of the speed correlation grows with the flock's extent $`L`$[^cavagna2022], with a measured slope of $`0.36`$[^cavagna2010]. For each seed, `speed_correlation_m` averages the first zeros measured in meters over the sampled frames with a crossing. The slope comes from [`linregress`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.linregress.html) on these means against each flight's mean extent. The test requires at least three finite pairs across at least two sizes, variation in extent, and a two-sided $`t`$ interval on the slope that includes $`0.36`$ at the chosen confidence level (*95% by default*).

Starling flocks are denser at the border than in the interior[^ballerini2008b]. For each of the last ten frames, `spacing_difference_m` subtracts the mean nearest-neighbor distance on the [α-shape's border](../results/still-air.md) from the mean in its interior. A seed with no interior in any of those frames has no reading. The difference averaged over frames and then over finite seeds must be positive at every size. A size with no finite reading fails. The inverse-cube density ratio gives extra weight to close pairs and can exceed one even when mean spacing is wider on the border.

Only a full fit that passes both checks qualifies for adoption. The flight saves the measurements and the verdict. Adoption means replacing the component defaults with the fitted values and regenerating the still-air and escape results. [The Calibration](../results/calibration.md) records the fitted values and held-out results whether the fit passes or fails.

## Running the Calibration

`thermur fly calibration` runs the full search and held-out evaluation and saves the resulting `DataTree` to `calibration.nc` under `data/runs/`. For a faster check that runs in about three minutes, `thermur fly reduced_calibration` runs `Calibration.reduced()` at 30 drones, 2 seeds, 3 generations (`popsize=3`, 12 candidates per generation), and held-out sizes of 30, 100, and 300 drones over 2 seeds.

[^metz2021]: Metz et al. 2021. "Gradients are Not All You Need." arXiv:2111.05803 [cs.LG]. <https://doi.org/10.48550/arXiv.2111.05803>

[^ballerini2008a]: Ballerini et al. 2008. "Interaction ruling animal collective behavior depends on topological rather than metric distance: Evidence from a field study." *Proceedings of the National Academy of Sciences* 105(4): 1232–1237. <https://doi.org/10.1073/pnas.0711437105>

[^cavagna2010]: Cavagna et al. 2010. "Scale-free correlations in starling flocks." *Proceedings of the National Academy of Sciences* 107(26): 11865–11870. <https://doi.org/10.1073/pnas.1005766107>

[^vasarhelyi2018]: Vásárhelyi et al. 2018. "Optimized flocking of autonomous drones in confined environments." *Science Robotics* 3(20): eaat3536. <https://doi.org/10.1126/scirobotics.aat3536>

[^cavagna2022]: Cavagna et al. 2022. "Marginal speed confinement resolves the conflict between correlation and control in collective behaviour." *Nature Communications* 13(1): 2315. <https://doi.org/10.1038/s41467-022-29883-4>

[^ballerini2008b]: Ballerini et al. 2008. "Empirical investigation of starling flocks: a benchmark study in collective animal behaviour." *Animal Behaviour* 76(1): 201–215. <https://doi.org/10.1016/j.anbehav.2008.02.004>
