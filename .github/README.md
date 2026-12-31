<div align="center">

<a href="https://thermur.fyi/"><picture><source media="(prefers-color-scheme: dark)" srcset="https://thermur.fyi/wordmark-dark.png"><img alt="Thermur" src="https://thermur.fyi/wordmark-light.png" width="395"></picture></a>

### *A starling murmuration that breaks around a wildfire the way it breaks around a falcon.*

<ruby><a href="https://www.python.org/downloads/"><img alt="Python" src="../docs/pages/public/badges/python.svg"><img alt="3.15+" src="https://img.shields.io/badge/3.15+-995500?style=for-the-badge"></a><rt></rt></ruby>
<ruby><a href="CONTRIBUTING.md#checks"><img alt="Package coverage" src="../docs/pages/public/badges/coverage.svg"><img alt="Coverage percentage" src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fthermur.fyi%2Fcoverage.json&amp;query=%24.percent&amp;suffix=%25&amp;label=&amp;style=for-the-badge&amp;color=995500"></a><rt></rt></ruby>
<ruby><a href="https://thermur.fyi/"><img alt="Docs" src="../docs/pages/public/badges/docs.svg"><img alt="thermur.fyi" src="https://img.shields.io/badge/thermur.fyi-995500?style=for-the-badge"></a><rt></rt></ruby>

</div>

*Thermur* simulates a flock of drones in which each one reads only [its own state, its nearest neighbors, and the air where it flies](https://thermur.fyi/methods/rules). The aim is for wildfire heat to play the part a hawk plays for a flock of starlings.

<a href="https://thermur.fyi/roost"><picture><source media="(prefers-color-scheme: dark)" srcset="../docs/pages/public/readme/flight-dark.webp"><img src="../docs/pages/public/readme/flight-light.webp" alt="Drones circle the roost as their alignment, spacing, and height change." width="100%"></picture></a>

[Orbit the flock](https://thermur.fyi/roost), follow the ringed drone, or watch from overhead.

## 🐦‍⬛ In Still Air

- Across all six flock sizes in the [still-air sweep](https://thermur.fyi/results/still-air#the-run), the drones flew less closely aligned than the starlings in the field study
- [Mean nearest-neighbor distance](https://thermur.fyi/results/still-air#what-the-flock-does) fell from 99 m in a flock of 10 drones to 9 m in a flock of 3,000

<a id="quick-start"></a>

## ⌨️ Quick Start

```bash
git clone https://github.com/Jybbs/thermur.git
mise trust thermur
mise -C thermur install
cd thermur
mise exec -- thermur fetch sample
mise exec -- thermur fly
mise doctor project
```

[mise](https://mise.jdx.dev/) is the one tool to install first. If you [activate mise](https://mise.jdx.dev/cli/activate.html) in your shell, mise adds `.mise/bin/` to the path when you `cd` into the clone, so you can omit `mise exec --`. On its first run, `.mise/bin/thermur` builds `.venv` from `uv.lock`, so there’s nothing else to install.

`mise doctor project` checks the tools and environment and reports whether you’ve signed in to GitHub with `gh`. You can fly the sample without signing in. To contribute to *Thermur*, continue with [Setting Up the Clone](CONTRIBUTING.md#setting-up-the-clone).

## 🐦‍⬛ Read the Site

<p align="center">
<a href="https://thermur.fyi/"><picture><source media="(prefers-color-scheme: dark)" srcset="../docs/pages/public/readme/watch-dark.svg"><img alt="Watch: Thermur" src="../docs/pages/public/readme/watch-light.svg" width="260" height="116"></picture></a>
<a href="https://thermur.fyi/data/"><picture><source media="(prefers-color-scheme: dark)" srcset="../docs/pages/public/readme/fetch-dark.svg"><img alt="Fetch: Data" src="../docs/pages/public/readme/fetch-light.svg" width="260" height="116"></picture></a>
<a href="https://thermur.fyi/methods/rules"><picture><source media="(prefers-color-scheme: dark)" srcset="../docs/pages/public/readme/fly-dark.svg"><img alt="Fly: The Interaction Rules" src="../docs/pages/public/readme/fly-light.svg" width="260" height="116"></picture></a>
</p>

## ©️ Credit and License

The [plume data](https://thermur.fyi/data/) come from Moisseeva and Stull’s [WRF-SFIRE LES Synthetic Wildfire Plume Dataset](https://doi.org/10.20383/102.0314) (CC BY 4.0).

[Cite *Thermur*](../CITATION.cff) · [Contribute](CONTRIBUTING.md) · [MIT License](../LICENSE)
