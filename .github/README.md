<div align="center">

# 🔥 Thermur

### *Teaching Drone Flocks to See Fire Like Starlings See Hawks*

[![Python 3.15+](https://img.shields.io/badge/python-3.15+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Lightning](https://img.shields.io/badge/Lightning-2.0+-792ee5.svg)](https://lightning.ai/)
[![WandB](https://img.shields.io/badge/Monitoring-Weights%20%26%20Biases-ffcc00.svg)](https://wandb.ai/Thermur/thermur-imitation/workspace)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

</div>

---

<a id="quick-start"></a>

## ⌨️ Quick Start

Clone *Thermur* and build its locked environment:

```bash
git clone https://github.com/Jybbs/thermur.git
cd thermur
mise trust
mise install
mise x -- uv sync
source .venv/bin/activate
```

Activating the environment puts the `thermur` command on the path, whose `thermur fetch sample` downloads the sample **[Data](https://thermur.fyi/data/)** describes, and whose `thermur fly` flies the flock through the parametric threat and prints what the flight measures, by the rules **[Methods](https://thermur.fyi/methods/)** sets out.

---

## 🐦‍⬛ The Biological Inspiration

I've spent countless hours watching starling murmurations since my childhood in Western Massachusetts. During winter breaks from school, I'd walk through snow-covered fields at dusk, when thousands of starlings would gather before roosting. I still have a vivid memory from when I was about nine, watching a hawk cut through the flock directly overhead. What struck me wasn't just the synchronized beauty of their flight, but how instantly they transformed when threatened. The smooth, flowing patterns shattered into chaotic motion, with sharp directional changes and an even tighter ink-like density that painted the sky black wherever they went. Most remarkably, I could instinctively track the hawk's position by watching these ripples of disorder move through the flock.

**The invisible predator became visible through the birds' collective response.**

### From Tragedy to Technology

On June 30, 2013, nineteen members of the Granite Mountain Hotshots were fatally overtaken by the Yarnell Hill Fire. The crew's lookout had lost visual contact, and by the time the fire's convective plume reappeared, its lethal speed and direction left no time for escape. That incident, my own visit to the entrapment site, and the ever-increasing incidence of destructive wildfires have profoundly shaped my perspective. They underscore an ethical obligation to orient my work in machine learning directly toward preventing this kind of tragedy.

What's fundamentally challenging about firefighter entrapments like these is that the most critical information on a fireground—the instantaneous, localized flow of heat and air—is dangerously invisible. Anemometers provide numbers, but the human brain is wired for something far more primitive and powerful: the perception of coherent motion. Classic studies have shown that we can recognize complex activity from just a few moving points of light, a phenomenon known as "biological motion" perception.

### The Biomimetic Insight

What if wildfire could be recast as the "predator" in this biological system? Could we create a flock of robots that responds to thermal threats the way starlings react to a predator? Could we model their movement, measure their cohesion, and coordinate their alignment within the context of their flock? And most critically, could this system translate an invisible threat into a visual language that firefighters could intuitively understand?

**Thermur** (a portmanteau of "thermal" and "murmuration") was born from this biomimetic insight. With modern micro-robotics now capable of surviving brief excursions up to 475K, we can finally implement a system where:

> *A flock of robots, governed by the mathematical rules of a starling flock responding to a predator, learns to move in such a way that it not only survives the thermal chaos of a wildfire but also translates that chaos into a dynamic visual display that is immediately legible to a human under pressure.*

---

## 🏗️ Technical Architecture

Thermur orchestrates biomimetic flocking through a sophisticated machine learning pipeline that combines physics-based control with neural network policies:

### Core Technology Stack

| Component | Technology | Purpose |
|-----------|------------|---------|
| **Configuration** | [pydantic-settings](https://docs.pydantic.dev/latest/concepts/pydantic_settings/) | One frozen settings model, read from the `[tool.thermur]` table of `pyproject.toml` beneath a `THERMUR_` variable and a value passed in |
| **Pipeline** | [Apache Hamilton](https://hamilton.apache.org/) | Every step as a node of one graph, cached under `.cache/hamilton/` and recorded under `data/runs/` with the settings, the commit, the digest of `uv.lock`, and the platform |
| **Training** | [PyTorch Lightning](https://lightning.ai/) | Distributed training orchestration with automatic mixed precision |
| **Environment** | [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/) | Offline trajectory generation with WRF-Fire data |
| **Policy Network** | [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/) | Graph Neural Networks for topological neighbor interactions |
| **CLI** | [Typer](https://typer.tiangolo.com/) + [Rich](https://rich.readthedocs.io/) | Beautiful terminal interface with fire gradient effects |
| **Monitoring** | [Weights & Biases](https://wandb.ai/) | Real-time metrics ([view project](https://wandb.ai/Thermur/thermur-imitation/workspace)) |

### System Architecture

```mermaid
flowchart TB
    subgraph Data["🌐 <b>Data Pipeline</b>"]
        A["<b>WRF-SFIRE Dataset</b><br/>147 Simulations • 5.33 TB"]
        B["<b>NetCDF → Tensors</b><br/>Batched Episodes"]
        A --> B
    end

    subgraph Training["✨ <b>Training System</b>"]
        subgraph Expert["🕹️ <b>Expert Controller</b>"]
            direction TB
            C["<b>Murmuration Dynamics</b><br/>ηᵢ ~ N(0.70, 0.20) heterogeneity"]
            D["<b>Maximum Entropy Alignment</b><br/>k = 7 topological neighbors"]
            E["<b>Thermal Safety Filter</b><br/>T < 475K maintained"]
            C --> E
            D --> E
        end

        subgraph Learning["🧠 <b>Imitation Learning</b>"]
            direction TB
            F["<b>Offline Demonstrations</b><br/>10K trajectories"]
            G["<b>GNN Policy</b><br/>PyG Message Passing"]
            H["<b>Behavioral Cloning</b><br/>MSE(π(s), a*)"]
            F --> G
            F --> H
        end

        E ==> F
        H -.-> G
    end

    subgraph Monitor["🎨 <b>Monitoring</b>"]
        I["<b>Metrics:</b> χ, ξ/L, λ₂, Energy, R²"]
        J["<b>WandB Logger</b>"]
        K["<b>Live Dashboard</b>"]
        I --> J
        J --> K
    end

    Data ==> Training
    Training ==> Monitor

    style Data fill:#0b393b,stroke:#052123,color:#fff
    style Training fill:#495057,stroke:#343a40,color:#fff
    style Expert fill:#002958,stroke:#001a39,color:#fff
    style Learning fill:#372B47,stroke:#251d32,color:#fff
    style Monitor fill:#990a77,stroke:#660550,color:#fff
```

### Core Scientific Contributions

1. **Heterogeneous Behavioral Variance**: Individual noise amplitudes drawn from $`\eta_i \sim N(\mu=0.7, \sigma=0.20)`$ create the behavioral heterogeneity necessary for critical state dynamics. With an optimized mean value, this continuous spectrum of responses, ranging from strongly aligning agents with low $`\eta_i`$ to weakly aligning agents with high $`\eta_i`$, maintains elevated susceptibility $`\chi \sim N`$ and enables the scale-free correlations observed in natural murmurations.

2. **Topological Interactions**: Each agent responds to exactly $`k=7`$ nearest neighbors regardless of distance, matching empirical observations of starling behavior and enabling scale-free information transfer with propagation speeds of 15-45 m/s.

3. **Thermal Safety Constraints**: Smooth penalty-based safety using the Kreisselmeier-Steinhauser formulation, ensuring agents avoid thermal limits ($`T < 475K`$) through gradient-based corrections that integrate seamlessly with neural network training.

4. **Graph Neural Networks**: Permutation-equivariant architecture that naturally handles dynamic flock topologies through message-passing on k-nearest neighbor graphs, implemented with PyTorch Geometric.

---

## 📐 Mathematical Framework

The system bridges biological observation with robotic control through a unified theorem that maintains critical state dynamics while guaranteeing thermal safety. For complete derivations, see [`docs/mathematical-framework.md`](../docs/mathematical-framework.md).

### Unified Murmuration Control Theorem

Natural starling flocks achieve near-instantaneous information propagation through a delicate phase transition between order and disorder. We engineer this criticality through heterogeneous behavioral variance, where individual noise amplitudes $`\eta_i \sim N(\mu, \sigma=0.20)`$ create a continuous spectrum of responses. This heterogeneity, wherein some agents strongly align while others move more independently, generates the variance necessary for scale-free correlations.

Given $`N`$ agents with positions $`\mathbf{x}_i \in \mathbb{R}^3`$ and velocities $`\mathbf{v}_i \in \mathbb{R}^3`$, the control law:

$`
\hspace{0.5cm} \displaystyle
\mathbf{u}_i^* = \mathbf{u}_i^{\text{nom}} - \kappa \cdot \nabla T \cdot \sigma(-\rho c)
`$  
<br>

where the nominal control orchestrates multiple biologically-inspired components:

$`
\begin{aligned}
\mathbf{u}_i^{\text{nom}} = &\underbrace{\frac{8\lambda}{v_0^6}(v_0^2 - |\mathbf{v}_i|^2)^3\hat{\mathbf{v}}_i + \eta_i \boldsymbol{\xi}_i}_{\text{Quartic speed confinement}} + \underbrace{\sum_{j \in \mathcal{N}_k(i)} J_{ij} (\mathbf{v}_j - \mathbf{v}_i)}_{\text{Maximum entropy alignment}} \\
&- \underbrace{\gamma_{\text{sep}} \sum_{r_{ij} < r_{\text{min}}} \frac{\mathbf{r}_{ji}}{r_{ij}^3}}_{\text{Separation}} - \underbrace{\beta\nabla T + D\nabla\rho(1+2\theta_i)}_{\text{Environmental response}}
\end{aligned}
`$  

The quartic speed confinement term and maximum entropy alignment work together to maintain critical dynamics.
<br>

### The Mechanism of Criticality

In bird flocks, individuals exhibit varying degrees of alignment with their neighbors, creating a natural heterogeneity in the system. We model this through individual noise amplitudes drawn from a Gaussian distribution $`\eta_i \sim N(\mu, \sigma=0.20)`$, which enables continuous phase transitions.

Agents with low noise amplitudes strongly align with their neighbors, while those with high amplitudes move more independently. This continuous spectrum of behaviors rather than discrete states creates the variance necessary for critical dynamics. The resulting susceptibility $`\chi`$ scales with flock size $`N`$, confirming the system remains at criticality without requiring explicit anti-alignment mechanisms.

Each agent watches exactly 7 nearest neighbors regardless of distance. This "topological" rule means information spreads the same way whether the flock is spread out or compressed, enabling rapid response across the entire group.

### Speed Regulation Through Marginal Confinement

Natural flocks maintain remarkably stable cruising speeds despite constant interactions and perturbations. This stability emerges from marginal speed confinement, a mechanism where birds experience minimal resistance near their preferred velocity but increasingly strong restoring forces as they deviate further from it. The quartic potential structure, rather than the simpler quadratic forms often used in robotics, resolves a fundamental tension in collective behavior. It permits the speed fluctuations necessary for information propagation while preventing the flock from either dispersing into chaos or grinding to a halt.

Our implementation uses this biologically-validated mechanism instead of artificial damping, ensuring agents achieve their full cruising speed of 11.1 m/s rather than being artificially capped at lower velocities.

### Aerodynamic Realism

Starlings don't fly through still air. They navigate wind fields that constantly push and pull them, demanding continuous adjustment of their flight forces. Our physics incorporates realistic aerodynamic drag calibrated from wind tunnel measurements of European starlings, wherein drag depends on motion through the air mass itself rather than motion relative to the ground.

This distinction matters profoundly. A bird flying at 11 m/s into a 5 m/s headwind experiences the same aerodynamic forces as one flying at 16 m/s in calm air. Our agents exploit tailwinds to conserve energy, work harder against headwinds to maintain speed, and allow crosswinds to naturally drift them sideways. 

These dynamics emerge naturally from the physics rather than being explicitly programmed. The calibration from empirical bird flight data ensures that when our flock encounters the complex wind fields around wildfire plumes from WRF-Fire simulations, their responses match what we would observe in real starlings navigating similar conditions.

### Density Waves and Thermal Response

When starlings detect a hawk, waves of movement ripple through the flock at speeds of 15-45 m/s, much faster than any individual bird flies. These waves create dark bands that look like ink spreading through water. We reproduce this effect using reaction-diffusion equations, where crowding in one area causes neighboring regions to spread out, creating visible waves.

When the flock encounters high temperatures, these density waves combine with temperature gradient following. The result is a flock that flows away from heat while the density waves make the danger visible through the pattern of movement.

### Safety Guarantees

The thermal safety system uses smooth Kreisselmeier-Steinhauser penalties to guide agents away from dangerous temperatures. The gradient-based corrections create a continuous force field that intensifies near thermal boundaries, ensuring agents naturally avoid excessive heat without requiring optimization solvers.

This guarantees agents never exceed 475 K, the maximum safe temperature for the hardware. Unlike rule-based systems that might fail in unexpected situations, this mathematical approach ensures safety in all conditions.

### Emergent Properties

The unified control law produces emergent dynamics that match biological flocks without explicit programming. These properties arise naturally from the interplay between heterogeneous coupling, topological interactions, and active matter dynamics:

- **Critical State**: Maintained through heterogeneous noise $`\eta_i \sim N(\mu, \sigma=0.20)`$ creating behavioral variance
- **Rapid Response**: Information propagates at 15-45 m/s through topological networks
- **Scale-Free Dynamics**: Velocity correlations follow $`C(r) \sim r^{-1/3}`$ across all flock sizes
- **Robust Cohesion**: Topological interactions with k=7 neighbors ensure connectivity
- **Thermal Safety**: Smooth penalties maintain $`T < 475`$ K through gradient corrections

These emergent behaviors are verified through the comprehensive metrics suite described in [Monitoring & Metrics](#5-monitoring--metrics), ensuring the trained policy preserves the expert controller's critical dynamics.

---

## 🦾 Data Pipeline & Training

### WRF-SFIRE Dataset

The air the flock flies through comes from the large-eddy simulations of the [WRF-SFIRE LES Synthetic Wildfire Plume Dataset](https://doi.org/10.20383/102.0314), of which `mise fetch` downloads a slice of one output as a sample into `data/samples/`, at the digest the package pins. **[Data](https://thermur.fyi/data/)** (`docs/pages/data/index.md`) sets out what the sample holds, how the graph reads an output, the parametric threat it flies through where no output is named, and how to reach the full dataset.

### Training Workflow

The imitation learning pipeline leverages [PyTorch Lightning](https://lightning.ai/) for training orchestration and [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/) for graph-based learning:

#### 1. Expert Trajectory Generation

The physics-based controller generates optimal trajectories using [Pydantic](https://pydantic.dev/)-validated configuration:

```python
from thermur.imitation.controller import MurmurationController, ThermalPenalty
from config.imitation.controller  import MurmurationModel, SafetyModel

# Create thermal safety filter
safety  = SafetyModel(
    ks_kappa         = 100.0,  # Penalty weight
    ks_rho           = 30.0,   # Sharpness parameter
    max_temperature  = 475.0,  # Critical threshold [K]
    thermal_alpha    = 2.5     # Convergence rate
)
penalty = ThermalPenalty(safety)

# Expert maintains critical state through heterogeneous noise
expert = MurmurationController(
    mmm     = MurmurationModel(
        agent_count         = 30,    # Number of agents in flock
        heterogeneity_mean  = 0.7,   # Mean noise amplitude μ
        heterogeneity_std   = 0.20,  # Noise heterogeneity σ
        j_base              = 1.3,   # Uniform coupling strength J₀
        k_neighbors         = 7,     # Topological interaction
    ),
    penalty = penalty,
    safety  = safety
)
```

#### 2. Behavioral Cloning with GNN

The [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/) GNN learns from expert demonstrations:

```python
from thermur.imitation.training.policy import GNNPolicy
from torch_geometric.nn                import GCNConv

class GNNPolicy(LightningModule):
    def __init__(
        self,
        architecture : ArchitectureModel,
        metrics      : MetricsFactory,
        optimizer    : Callable[..., Optimizer],
        scheduler    : Callable[..., LRScheduler]
    ):
        super().__init__()
        # Build GNN layers with PyTorch Geometric
        dim, n = architecture.hidden_dim, architecture.num_layers
        layers = lambda m: ModuleList([m(dim, dim) for _ in range(n)])

        self.activation = getattr(nn, architecture.activation)()
        self.convs      = layers(GCNConv)
        self.decoder    = Linear(dim, 3)     # 3D actions
        self.encoder    = Linear(13, dim)    # Node features
        self.grus       = layers(GRUCell)

    def training_step(self, batch, batch_idx):
        # Behavioral cloning loss
        actions_pred = self(batch)
        loss = mse_loss(actions_pred, batch.action)
        self.log("train/loss", loss)
        return loss
```

#### 3. Dataset Generation

Using [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/) for efficient graph-based learning from offline trajectories:

```python
from torch_geometric.data           import Data, InMemoryDataset
from torch_geometric.data.lightning import LightningDataset

class ExpertDataset(InMemoryDataset):
    ...

    def process(self):
        # Generate expert trajectories using stratified sampling across snapshots
        self.generator.wrf.load_datasets(self.raw_paths)

        trajectory_frames  = int(
            self.trajectory_duration / self.generator.physics.timeframe
        )
        n_snapshots        = self.generator.wrf.n_snapshots
        total_trajectories = n_snapshots * self.trajectories_per_snapshot

        data_list = []
        for snapshot_idx in range(n_snapshots):
            for _ in range(self.trajectories_per_snapshot):
                # Each trajectory uses consistent environmental conditions
                trajectory = self.murmuration.generate_trajectory(
                    generator    = self.generator,
                    num_frames   = trajectory_frames,
                    snapshot_idx = snapshot_idx
                )
                # Each trajectory is list of Data(x=[N,13], action=[N,3], edge_index=[2,E])
                data_list.extend(trajectory)

        self.save(self.collate(data_list), self.processed_paths[0])

    @classmethod
    def as_lightning_datamodule(
        cls,
        batch_size  : int,
        controller  : DictConfig,
        environment : DictConfig,
        generator   : TrajectoryGenerator,
        hardware    : HardwareModel,
        murmuration : MurmurationController,
        train_split : float,
        ui          : ThermurUI
    ) -> LightningDataset:
        # Create dataset with all necessary components for generation
        dataset = cls(
            controller                = controller,
            environment               = environment,
            generator                 = generator,
            murmuration               = murmuration,
            sample_url                = environment.dataset.sample_url,
            trajectories_per_snapshot = environment.dataset.trajectories_per_snapshot,
            trajectory_duration       = environment.dataset.trajectory_duration,
            ui                        = ui
        )

        # Random train/val split with PyG's index_select
        train_size = int(len(dataset) * train_split)
        indices    = torch.randperm(len(dataset))

        return LightningDataset(
            batch_size    = batch_size,
            num_workers   = hardware.num_workers,
            pin_memory    = hardware.pin_memory,
            train_dataset = dataset.index_select(indices[:train_size]),
            val_dataset   = dataset.index_select(indices[train_size:])
        )
```

#### 4. Safety Validation with Thermal Penalties

Every control command passes through the [QPTh](https://github.com/locuslab/qpth)-based safety filter:

```python
# Thermal constraint: c(x,u) = ∇T·u + α(T_max - T) ≥ 0
# Solved as QP: min ||u - u_nom||² s.t. ḣ(x,u) ≥ -α·h(x)
u_safe = cbf_filter.filter(flock_state, u_nominal)
```

#### 5. Monitoring & Metrics

The comprehensive metrics suite evaluates both imitation learning performance and preservation of emergent flocking behaviors:

**Imitation Learning Metrics:**

- **Acceleration**: Tracks average control effort to ensure physically plausible forces

- **MAE/RMSE/R²**: Measure how accurately the policy reproduces expert actions, with MAE < 1.0 m/s² indicating excellent imitation

- **Velocity**: Monitors mean flight speed remains realistic (9-12 m/s for starlings)

**Emergent Behavior Metrics:**

- **Correlation Length $`\xi/L`$**: Measures normalized spatial scale where velocity correlations decay to threshold. The ratio $`\xi/L \approx 0.35`$ indicates near-critical scale-free correlations characteristic of natural murmurations.

- **Effective Energy $`E = -\sum J_{ij} \mathbf{s}_i \cdot \mathbf{s}_j`$**: Tracks the maximum entropy energy function with uniform coupling, where behavioral variance from heterogeneous noise drives phase transitions.

- **Fiedler Value $`\lambda_2`$**: Quantifies algebraic connectivity via the second smallest eigenvalue of the graph Laplacian, computed efficiently using adaptive Lanczos iteration. Positive values ensure flock cohesion.

- **Noise Heterogeneity**: Monitors variance in individual noise amplitudes to maintain critical dynamics

- **Susceptibility $`\chi`$**: Measures collective responsiveness via integrated velocity correlations $`\chi = (1/N) \sum_{i \neq j} \langle \delta \tilde{\phi}_i \cdot \delta \tilde{\phi}_j \rangle`$ within interaction radius. At criticality, $`\chi`$ scales with system size as $`\chi \sim N^{\gamma/3\nu}`$.

**Dynamic Response Metrics:**

- **Clustering Coefficient**: Measures local neighborhood cohesion via ratio of closed triangles to possible triangles

- **Orientation Wave**: Detects density waves by measuring spatial gradients in heading angles (0.15-0.40 rad/m during murmurations)

- **Pairwise Coherence**: Quantifies local velocity alignment via mean pairwise dot products $`C = \langle \hat{v}_i \cdot \hat{v}_j \rangle_{i \neq j}`$, capturing coordination during maneuvers

- **Polarization**: Measures global directional order via $`\Phi = |\langle \hat{v}_i \rangle|`$ with natural murmurations exhibiting $`\Phi \approx 0.96 \pm 0.03`$

- **Thermal Reactivity**: Quantifies collective threat response via velocity-temperature spatial correlation

**Safety Metrics:**

- **Temperature**: Average thermal exposure across the flock

- **Thermal Violations**: Minimized through smooth penalty corrections

---

## 🔧 Installation & Development

### System Requirements

- **Python**: 3.15, installed by mise at the version `.mise/config.toml` pins
- **Rust and maturin**: installed by mise at the versions `.mise/config.toml` pins (with `clippy` and `rustfmt`), to compile the `thermur_core` extension under `crate/` during `uv sync`
- **Node and Bun**: installed by mise at the versions `.mise/config.toml` pins, for the docs site under `docs/`
- **Storage**: 81MB for sample data, 6TB for full dataset
- **OS**: Linux on x86-64 or arm64, or macOS 15 or later on Apple silicon, each a platform `.mise/mise.lock` records every pinned tool for, or Windows through WSL2, since the tasks under `.mise/tasks/` run in bash. No other macOS installs the wheels `uv.lock` resolves, because [netCDF4](https://pypi.org/project/netCDF4/1.7.5.1.post1/#files)'s macOS wheels need macOS 15 and [JAX](https://docs.jax.dev/en/latest/installation.html) publishes macOS wheels for Apple silicon alone

### Installation

*Thermur* pins Python, [uv](https://docs.astral.sh/uv/), Rust, [maturin](https://www.maturin.rs/), Node, and [Bun](https://bun.sh/) through [mise](https://mise.jdx.dev/), and `uv.lock`, `Cargo.lock`, and `docs/bun.lock` record the version every dependency resolves to on each platform, so a fresh clone installs those same versions and compiles the `thermur_core` extension from `crate/` on every platform System Requirements lists, the site's packages on the first `site` task it runs. The commands under Quick Start build that environment, after which one command reports any condition the clone still lacks, beside the command that supplies it:

```bash
mise doctor project
```

Worktrees and standalone clones share downloads through the default uv, Cargo, and Bun caches. Each checkout keeps its own `.venv`, `target/`, `docs/node_modules`, and Vitest modules under `.cache/vitest/modules`.

CI restores downloads by platform, runtime, and lockfile. When a lock changes, the package manager can reuse matching downloads from the previous lock. Only `warm.yml` on `main` saves download archives. The Python suite runs without a persistent JAX compilation cache.

A manual run of `warm.yml` on a development branch runs each suite on two fresh runners. One starts with empty caches. The other restores the download archive for the current lockfile, installs offline, and runs the suite. Verification fails if `main` has yet to save a matching archive.

### Tasks

Each operation runs as a mise task, and the tasks that run the formatter and pytest run them at the versions `uv.lock` holds rather than any copy the machine already carries. A test or check task that declares its `sources` skips its run while no file it reads has changed since its last pass, and `mise run --force <task>` runs it anyway:

| **Task** | **What It Does** |
|---|---|
| `mise test` | Runs the test suite through pytest on every core, passing any further arguments to it, so `--numprocesses=0` runs it on one process and `--collect-only` lists the tests on one process and exits 0, which `mise run --force py:test -- --collect-only` repeats where no file the suite reads has changed |
| `mise affected` | Runs the tests [pytest-testmon](https://testmon.org/) selects for the changes since the merge base with `main`'s upstream, or `main` where it tracks none, each test counted as reading the Python it ran and every tracked text file with an extension it opened, tracing no child process a test starts, or the whole suite where selection fails, a Python manifest or lock, a Cargo manifest or lock, or a file under `.mise`, `.cargo`, or `crate` changed or a file other than Python was added or renamed, passing any further arguments to pytest |
| `mise coverage` | Runs the suite under coverage, writes the HTML report under `.cache/coverage/html`, and prints the report for each file, failing below 95% on the total every worker measured, or under `--domain=<name>` runs the test folders `.github/workflows/ci.yml` lists for that domain, copies their coverage data to `.cache/coverage/domains/<name>/data`, and writes no report |
| `mise run py:combine` | Combines the coverage data of each domain named after it from `.cache/coverage/domains`, without checking that the domains ran at one commit, then writes the same reports, failing where no domain is named, a domain has no readable data, or the combined total is below 95% |
| `mise check` | Reports every rewrite and lint finding [*Prose*](https://prose.fyi) makes over `.mise/lib`, `.mise/tasks`, `src`, and `tests`, and checks `.mise/mise.lock` outside GitHub Actions |
| `mise run rs:check` | Reports every Rust formatting rewrite and Clippy finding in the compiled core |
| `mise run rs:test` | Runs the Rust unit test suite in the compiled core |
| `mise format` | Rewrites the Python source to *Prose*'s style |
| `mise inspect` | Holds the Python version, the uv release, the maturin release, the license, and the site's pins on Vitest's coverage provider and on Node's types to one value across the files restating them, the files `mise render` writes to the declarations they are written from, every footnote marker under a study's key to an entry in `docs/pages/references.bib`, every `bun install` a task runs to the lockfile and no task to `bunx`, `CITATION.cff` to the manifest's version, license, repository, and authors, every file naming a label to `.github/labels.toml`, the checks `.github/CONTRIBUTING.md` lists, and the command beside each, to the rows of each pull-request workflow and the tasks they run, every `uv run` a task runs to `--exact --locked`, every task to what `mise tasks validate` accepts and every task alias to a word `mise --help` does not list, each task script's pins to the versions `uv.lock` resolves, the programs under `.mise/bin/` to one script, the build requirements and every package the site's manifests install to exact pins, the wheel's `packages` and scripts to modules it carries, every workflow to one gate and its summary page to that gate, apart from the task table each row writes, every check a ruleset requires to the gate a pull-request workflow ends on, every action from another repository to one commit, every job to one runner image, every input a step passes a composite action to one its manifest declares, each composite action's manifest to no YAML anchor, the tool subsets `🐦‍⬛ Warm` saves, and each cache key to end on a hash of files whose change runs `🐦‍⬛ Warm` |
| `mise ci` | Runs `mise doctor project`, then every task a row of the pull-request workflows runs, except that the suite runs whole under `mise coverage` in place of its domains and `py:combine`, finishing every one even where one fails |
| `mise labels` | Creates or updates every label `.github/labels.toml` declares on GitHub after a prompt, then lists each live label it omits |
| `mise rulesets` | Applies the rulesets under `.github/rulesets/` and every setting `.github/settings.toml` declares to GitHub after a prompt, beside the description, the homepage, and the topics `pyproject.toml` declares, and lists each live ruleset no file names |
| `mise lockfile` | Verifies `uv.lock`, the lockfile beside each task script declaring its own dependencies, `.mise/mise.lock`, `Cargo.lock`, and `docs/bun.lock` against their manifests, that the lock holds every pinned tool for the running platform and every platform it records, and that `mise ls-remote` lists each version `.mise/config.toml` pins as a release older than the window `exclude-newer` declares in `[tool.uv]` of `pyproject.toml` |
| `mise relock` | Re-resolves every lockfile after its manifest changes, to releases older than the window `exclude-newer` declares in `[tool.uv]` of `pyproject.toml` |
| `mise scan` | Runs `mise audit --no-global` for pinned tools, `cargo deny --locked check advisories` for Rust crates, `uv audit --locked` for the project and each script, and `bun audit` for the site. A failed lookup or an unchecked tool fails the scan, except for the pinned Rust compiler, which has no OSV source |
| `mise lift` | Prints one table of every pin lagging its newest release across mise, uv, Bun, the actions the workflows pin, the runner image every job runs on, and the wrangler release `🐦‍⬛ Pages` deploys through, counting for mise, uv, Bun, and the actions only a release older than the window `exclude-newer` declares in `[tool.uv]`, then tries the lift through `mise ci` in a scratch clone under `--try` and writes it under `--write`, leaving each pin a `--hold` names where it stands for that run, and each pin `[tool.thermur.holds]` in `pyproject.toml` records there on every run, its reason printed beside it |
| `mise bump` | Moves `[project].version` in `pyproject.toml` to the next minor release, the next patch or major one under `--patch` or `--major`, or the version given, carrying `uv.lock` and the `version` of `CITATION.cff` with it |
| `mise release` | Releases the version `pyproject.toml` names on `main`, checking it, showing the draft's notes, and publishing only on a person's approval, then numbering the next release under `--next`, or rehearsing under `--dry-run` |
| `mise vet` | Validates TOML with Taplo and workflow syntax with actionlint through hk, then audits the workflows and the composite action through zizmor, online under GitHub Actions and offline on a laptop |
| `mise fetch` | Downloads the WRF-SFIRE sample from the address its pinned digest keys and checks it against that digest before moving it into `data/samples/` |
| `mise browse` | Opens Hamilton's experiment viewer over the runs `thermur fly` records under `data/runs/`, passing any further arguments to it |
| `mise render` | Writes the identity the docs site reads out of the declaration in `src/thermur/identity/`, and into each Markdown page the table or list of each region out of the record that region is written from, and the footnote definition of every study it cites out of `docs/pages/references.bib` |
| `mise measure` | Writes the means and standard errors the docs site's charts of the interaction rules draw, out of the coupling and heading trials of the run under `data/runs/` it is given |
| `mise cite` | Prints the footnote definition of each study whose key it is given, out of `docs/pages/references.bib`, for pasting into an issue, a pull request, or a comment |
| `mise press` | Builds the docs site into `docs/.vitepress/dist`, failing on a link between pages that leads nowhere, and skipping the build while no file it reads has changed |
| `mise serve` | Serves the docs site, reloading a page as it is edited |
| `mise links` | Checks every link, asset, and heading fragment in the built site, the README, and the contributor guide offline, holding each guide's fragments to the headings GitHub writes |
| `mise lint` | Checks TypeScript formatting through hk and oxfmt, then lints the site, the release script's record, and their suites through Oxlint |
| `mise typecheck` | Type-checks the site's TypeScript, and the scripts under `.github/scripts` with their suite, through `tsc` |
| `mise cruft` | Reports every unused file, export, and dependency in the site, and every import cycle, through knip |
| `mise run site:test` | Runs the site's Vitest suite and then the one under `tests/scripts`, passing any further arguments to both |
| `mise run site:affected` | Runs the tests of the site and of `tests/scripts` through Vitest's `--changed` from the merge base with the upstream of `main`, or `main` where it tracks none. Runs both whole suites if Git cannot compute the diff, a lockfile, a `package.json`, a file under `.mise`, the Vitest configuration, or a module it imports changed, or a file other than Python was deleted or renamed. Runs the whole suite of `tests/scripts` if `.github/labels.toml`, `.github/PULL_REQUEST_TEMPLATE.md`, `pyproject.toml`, or a file under `.github/scripts` or `tests/scripts/fixtures` changed. Passes any further arguments to Vitest and returns its exit status without retrying |
| `mise run site:coverage` | Runs the site's suite under coverage, failing below 95% on statements, branches, functions, or lines, then the suite under `tests/scripts`, whose coverage is not measured |

[`.github/CONTRIBUTING.md`](CONTRIBUTING.md) takes a contributor from a clone to a merged pull request, then sets out the code's style, the checks each pull request runs, how a release is made, and the labels each issue and pull request takes.

---

## 📁 Project Structure

The repository holds the pinned toolchain and its tasks, the Cargo workspace and compiled core under `crate/`, the Python package the audit and the pipeline run from and its test suite, the docs site and the documentation pages, and each manifest beside its lockfile, with the gitignored `data/` holding the sample `mise fetch` downloads under `samples/` and the record of each run under `runs/`:

```
thermur/
├── .cargo/
│   └── config.toml                 # Cargo registry minimum publish age
│
├── .github/
│   ├── actions/provision/          # The composite every job installs mise and its tools through
│   ├── CONTRIBUTING.md             # From a clone to a pull request, the style, the checks, releasing, and the labels
│   ├── ISSUE_TEMPLATE/             # The spec and bug templates
│   ├── labels.toml                 # Every label with its color and description
│   ├── PULL_REQUEST_TEMPLATE.md    # The sections every pull request carries
│   ├── README.md                   # This page, which GitHub shows ahead of any README at the root
│   ├── release.yml                 # The release-notes category each label files under
│   ├── rulesets/                   # The protection on main and on every tag, which mise rulesets applies
│   ├── scripts/                    # What mise release runs, and the template each workflow's gate writes its summary from
│   ├── settings.toml               # Every repository setting no ruleset carries
│   └── workflows/                  # 🐦‍⬛ CI on a pull request, and 🐦‍⬛ Draft, 🐦‍⬛ Pages, and 🐦‍⬛ Warm on main
│
├── .mise/
│   ├── bin/                        # The script each task runs Prose, pytest, and thermur through
│   ├── config.toml                 # Pinned Python, uv, Rust, maturin, Node, Bun, lychee, and zizmor, the environment, and the doctor checks
│   ├── lib/                        # The shell functions the lock tasks share
│   ├── mise.lock                   # Locked tool downloads and checksums
│   └── tasks/                      # The data, docs, gha, lock, py, repo, rs, and site tasks
│
├── crate/
│   ├── Cargo.toml                  # The `thermur-core` crate manifest, built as the `thermur_core` PyO3 extension
│   ├── pyproject.toml              # The maturin build manifest `pyproject.toml` installs `thermur-core` from
│   └── src/                        # The compiled flight integrator, radio, slots, Brownian paths, and statistics
│
├── data/
│   ├── samples/                    # The WRF-SFIRE sample `mise fetch` downloads
│   └── runs/                       # The record of each recorded run and the tables it saved
│
├── docs/
│   ├── .vitepress/                 # The docs site's configuration and theme
│   ├── pages/                      # Every page the docs site at https://thermur.fyi/ builds
│   │   ├── public/                 # The logo's files and the headers Cloudflare Pages serves the site with
│   │   └── references.bib          # Every study a page can cite, each with its annotation and priority
│   ├── package.json                # The docs site's packages, each an exact pin, and knip's settings, beside bun.lock
│   └── mathematical-framework.md   # Complete mathematical formulation
│
├── src/thermur/
│   ├── cli/                        # The `thermur` command line, one module per command group
│   ├── controller/                 # The composite each drone flies by, its slots, and the components borrowed from other physical systems that fill them
│   ├── docs/                       # The bibliography's records, the files `mise render` writes into the docs site and each page, and the trials `mise measure` writes
│   ├── environment/                # The WRF-SFIRE output, the parametric threat, the sample, and the air a flight samples
│   ├── identity/                   # The palette, the faces and the font files they ship as, the marks, and the tagline, declared once
│   ├── metrics/                    # The flight over seeds, the statistics its frames give, and the trials flying each slot's candidates against the reference
│   ├── pipeline/                   # The settings, the Hamilton graph and its cache, and each run's record
│   ├── repo/                       # The checks `mise inspect` runs, the records `mise rulesets` sends, the lift `mise lift` reports, and the clone the `repo` tasks and the pipeline read
│   └── startup/                    # The entry point `site` calls in every interpreter the environment starts, loading each top-level import lazily
│
├── tests/
│   ├── kit/                        # The Vitest suite of the site's component kit under docs/kit
│   ├── py/                         # The pytest suite, mirroring src/thermur, with tests/py/core covering thermur_core, tests/py/tasks covering the tasks and .mise/bin, and tests/py/scale flying the largest flock
│   ├── scripts/                    # The Vitest suite of the scripts under .github/scripts, which runs under Bun
│   └── site/                       # The docs site's Vitest suite
│
├── Cargo.lock                      # Locked Rust crate dependencies for the workspace
├── Cargo.toml                      # Cargo workspace manifest, shared crate pins, and Clippy lints
├── CITATION.cff                    # The citation GitHub's "Cite this repository" link reads
├── pyproject.toml                  # Package configuration, its dependencies, and each tool's table
└── uv.lock                         # Locked dependencies
```

---

## 📖 Citation

To cite *Thermur*, use the *"Cite this repository"* link in the repository's sidebar, where GitHub offers APA and BibTeX citations built from `CITATION.cff`. For the WRF-SFIRE dataset:

```bibtex
@dataset{moisseeva2020wrfsfire,
  author    = {Moisseeva, Nadya and Stull, Roland},
  title     = {WRF-SFIRE LES Synthetic Wildfire Plume Dataset},
  year      = {2020},
  publisher = {Federated Research Data Repository},
  doi       = {10.20383/102.0314}
}
```

---

## ©️ License

*Thermur* is released under the MIT License, whose full text is in [`LICENSE`](../LICENSE).
