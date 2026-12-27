# Contributing to Thermur

Every change to *Thermur* starts from an issue, lands on a branch named for that issue, and reaches `main` through a pull request that is reviewed and then squash-merged. This guide follows that path from a fresh clone to a merged pull request, then sets out the style the code takes, how a page cites a study, the checks each pull request runs, and the labels that sort each issue and pull request.

## Setting Up the Clone

1. Build the locked environment through the commands under [Quick Start](README.md#quick-start) in the README, which install every tool `.mise/config.toml` pins and then the packages `uv.lock` resolves.
2. Run `mise exec -- gh auth login`, which signs the `gh` that `.mise/config.toml` pins in to GitHub for the `gh api` calls `mise scan` makes. Only a contributor needs it, so Quick Start leaves it out.
3. Run `mise doctor project`, which names any condition the clone still lacks, a `gh` that is not signed in among them, beside the command that supplies it.

Each checkout keeps its own `.venv`, `docs/node_modules`, and Vitest modules. Worktrees share the uv and Bun download caches. Only the warm workflow on `main` saves download archives and JAX compilations. Its manual check compares fresh installs with offline installs from those archives and verifies that the package suite reads a cached compilation.

To refresh the README flight after changing the roost or the composite, set `CHROMIUM` to your Chromium executable, run `mise run site:record`, and commit both WebP files and their stamp together. Run `mise run repo:audit` to check the recordings against their sources.

## From an Issue to a Pull Request

1. Open an issue through the [spec or bug template](https://github.com/Jybbs/thermur/issues/new/choose), naming what is wrong and what has to change, and the issue takes its labels from the table under Labels below.
2. Branch from `main` as `<issue>/<slug>`, the issue's number followed by at most three words from its title (*`12/seeded-trajectories`*).
3. Write the change beside the tests that pin it, running `mise affected` as it grows, which runs each test whose own process ran a changed Python file or opened a changed tracked text file whose name carries an extension, counting every change since `main`'s upstream, which every fetch moves, or since `main` where it tracks none, and `mise run site:affected`, which runs each of the site's tests importing a changed module or naming a changed file through `import.meta.glob`. Each runs its whole suite where a file every one of its tests shares changes, `uv.lock`, `pyproject.toml`, or a file under `.mise` for the package's, which runs it too where a file other than Python was added or renamed, and a lockfile, a `package.json`, a file under `.mise`, or the Vitest configuration for the site's, which runs it too where a file other than Python was deleted or renamed, whereas a change inside a function that a test reaches only through a child process runs that test only under `mise ci`. Then run `mise format` and run `mise ci`, which runs every check under [Checks](#checks) below, until it passes. After editing `pyproject.toml`, `.mise/config.toml`, or `docs/package.json`, run `mise relock`, so the lockfile it rewrites lands in the same commit.
4. Commit in the form `type(scope): description`, its type one of `feat`, `fix`, `refactor`, `chore`, `docs`, or `test`, and its scope the part of the package the commit touches (*`cli`, `config`, `controller`, `environment`, `metrics`*) or `docs`, `build`, or `ci`.
5. Open a pull request titled `[<issue>] <the issue's title>`, filling in the sections its template carries, whose Related Issues line closes the issue on merge.

Each pull request is squash-merged into one commit on `main` titled after the pull request, which is why the title rather than any commit on the branch carries the issue's number.

## Code Style

[*Prose*](https://prose.fyi) settles the style of the Python under `.mise/tasks`, `src`, and `tests` from the one `[tool.prose]` table in `pyproject.toml`. `mise format` rewrites the source to that style, and `mise check` reports every rewrite the formatter would make beside every lint finding. A lint finding is fixed in the source or held out with `# prose: ignore[<rule>]` on the line it anchors on, which silences that one rule on that one line. A `# prose: skip` trailing the opening line of a construct keeps the line breaks the formatter would reflow there and the construct's place among its siblings, while the lines inside it still take the formatter's other rewrites. The marker silences no lint finding.

## Citing a Study

A page cites published work through a footnote whose label is the study's key in `docs/pages/references.bib`, the first author's surname and the year in lowercase (*`cavagna2010`*), with a letter after the year telling apart two studies one author published that year (*`ballerini2008a`, `ballerini2008b`*). The file holds one entry per study, in the order of its key, each carrying an `annote` on what the study measured, how close it sits to *Thermur*, and how much it can shape the composite, and a `priority` of `prio1`, `prio2`, or `prio3`, the values JabRef writes in its priority field for high, medium, and low. Each study is read in full before it enters, whereas one that no open copy reaches enters from its abstract, with an `annote` that says so and claims nothing about the study the abstract does not state. Wherever a journal has published a study, the entry records that version rather than a preprint, since peer review has checked it and a preprint's figures can differ from the published ones. A preprint enters only where no journal has published the study.

1. Add the study to `docs/pages/references.bib` as an `@article`, or, for a preprint, as the `@misc` arXiv's BibTeX export writes, naming its `archiveprefix`, `eprint`, and `primaryclass`, beside the `doi` arXiv assigns it and the `year` of its first version, whereas the export writes the latest version's. A standard a series numbers, such as an RFC, enters as a `@techreport` naming the series as its `type` beside its `number`.
2. Type only the marker in the page (*`[^cavagna2010]`*), then run `mise render`, which writes the definition of every study the page cites at its end, in the order the page first cites each, and removes the definition of one it no longer cites.
3. Paste what `mise cite <key>` prints beneath the text of an issue, a pull request, or a comment citing the study, since no render reaches that text.

`mise inspect` fails where a page's definitions differ from what `mise render` writes, and where a marker under a study's key names no entry in the file.

## Checks

Every pull request runs `🐦‍⬛ CI`, whose `🧭 Scope` job reads the changed files and chooses the package's checks, the site's, or both. The package's checks run unless every changed file is the site's own code under `docs/.vitepress/` or one of the site's or the kit's tests under `tests/site/` and `tests/kit/`, a TOML file or a file under `docs/.vitepress/lib/rendered/` aside, and the site's checks run where a changed file is one the site reads. Each check below runs one task, so the command beside it runs the same task on a laptop:

| **Check** | **Runs Locally** | **Fails When** |
|---|---|---|
| `🪵 Lockfiles` | `mise lockfile` | `uv.lock`, `.mise/mise.lock`, `docs/bun.lock`, or the lockfile beside a task script drifts from its manifest, `.mise/mise.lock` lacks a pinned tool, a platform entry, or a checksum, or `.mise/config.toml` pins a version `mise ls-remote` does not list for its tool as a release older than the window `exclude-newer` declares in `[tool.uv]` of `pyproject.toml` |
| `⛈️ Advisories` | `mise scan` | A pinned tool or locked package has an advisory outside the exceptions below, an exception has a fixed release, or a scan is incomplete |
| `🪻 Prose` | `mise check` | *Prose* reports a rewrite or a lint finding, each shown as an annotation on the line it concerns |
| `🕊️ Flight` | `mise coverage` | A test of the command line, the controller, the environment, the pipeline, or the startup entry point fails under coverage, or one of those suites fails to collect |
| `🌡️ Metrics` | `mise coverage` | A test of the metrics, the measured properties of the flock and their calibration, fails under coverage, or the suite fails to collect |
| `🌌 Scale` | `mise coverage` | The five-minute flight of 1,000 drones, the largest scale the suite flies, fails under coverage, or the suite fails to collect |
| `🧰 Tooling` | `mise coverage` | A test of the tasks, the repository's checks, the site's render, or the identity, or of the suite's own isolation and scheduling, fails under coverage, or one of those suites fails to collect |
| `☂️ Coverage` | `mise run py:combine` | The package's coverage, combined from the flight, metrics, scale, and tooling tests, falls below 95%, or any of those rows handed over no data |
| `🧯 Audit` | `mise inspect` | A check under `src/thermur/repo/` makes a finding at the error level, such as a file restating a value otherwise than its source, or this guide naming a check or a label otherwise than the workflows or `.github/labels.toml` |
| `🗝️ Workflows` | `mise vet` | Taplo reports invalid TOML or a formatting difference, actionlint rejects a workflow, or [zizmor](https://docs.zizmor.sh/) cannot parse a workflow or the composite action, or finds a hazard in one, such as template injection, an unpinned action, an over-broad permission, checkout credentials left on disk, or a cache a privileged job restores |
| `🪁 Press` | `mise press` | VitePress fails to build a page, or a link between pages leads nowhere |
| `📻 Links` | `mise links` | A link, an asset, or a heading fragment in the site `🪁 Press` built, the README, or this guide names nothing it can reach |
| `🚿 Lint` | `mise lint` | oxfmt reports a formatting difference or Oxlint reports a finding in the site, the release script's record, or their tests |
| `🚩 Types` | `mise typecheck` | `tsc` reports a type error in the site's TypeScript, the scripts under `.github/scripts`, or their tests, or ripgrep finds a `.vue` file outside ignored paths in the site, kit, or a suite |
| `🪓 Cruft` | `mise cruft` | knip reports an unused file, export, or dependency in the site, or an import cycle |
| `🦺 Site Tests` | `mise run site:coverage` | A site test fails under coverage, the site's coverage falls below 95% on statements, branches, functions, or lines, or a test under `tests/scripts`, whose coverage is not measured, fails |

`🕊️ Flight`, `🌡️ Metrics`, `🌌 Scale`, and `🧰 Tooling` each run one domain of the Python suite through `mise coverage --domain=<name>`, which runs that domain's test folders and writes coverage data and no report, and `☂️ Coverage` then combines their data and attaches the report to the run's summary. `.github/workflows/ci.yml` lists each row's folders, and a test module outside every list fails a test. On a laptop, `mise coverage` with no argument runs the whole suite and reports it in one step.

`🐦‍⬛ CI` ends on a `📡 Readout` gate that waits on every other job and fails where any of them fails or is cancelled, the `🧭 Scope` job included, whereas a check left out for the paths changed counts as passed, so it is the one check a pull request has to pass. `mise ci` runs every row's task but `py:combine` once `mise doctor project` passes, its `mise coverage` enforcing the floor over the whole suite. The workflow skips every job while the pull request is a draft, and `📡 Readout` then reports as skipped, which GitHub counts as passing. Marking the draft ready for review runs the checks `🧭 Scope` chooses for its head, and each push after chooses and runs them again.

Run `mise run site:install` once, then `mise x -- hk install` to check staged files before each commit. The hook checks for merge conflicts and large files, validates workflows, checks TOML syntax and formatting, and runs Prose, oxfmt, and Oxlint without rewriting files. Run `mise x -- hk check --all` to check the whole checkout, or `mise x -- hk fix --step oxfmt` to format changed TypeScript files.

The scan reports two advisories on Python 3.15.3, [PSF-2026-54](https://osv.dev/vulnerability/PSF-2026-54) and [PSF-2026-56](https://osv.dev/vulnerability/PSF-2026-56). The exception in `.mise/lib/audit.py` applies only to that pin while mise lists no fixed release. The site has no exception, and an advisory id listed in `AUDIT_IGNORE`, under `[env]` in `.mise/config.toml`, sets that advisory aside only while GitHub lists no fixed version.

## Releasing

The `🐦‍⬛ Draft` workflow keeps a draft release open for the version `pyproject.toml` names on `main`. From a clean checkout of `main` at its remote head, with `gh` signed in to an account that may push, one command takes the draft to a published release:

```bash
mise release
```

The run checks the alerts, the checkout, the version, the draft, its workflows, and the milestone, then shows the notes. At a terminal it asks what the next version will be, offering the one an open issue already numbers or else the next patch, and asks for a yes to the notes and another to publishing. Those two cover every write that follows. On a release already published, it asks only before closing the milestone, and the version given is the approval to number it. Once the release is published, the run reads the tag back, files the issue that numbers the next version, opens the pull request that closes it from a temporary checkout, and turns on auto-merge. A rerun reads from GitHub what an earlier run finished and goes on from there.

| **Flag** | **Effect** |
|---|---|
| `--next <version>` | Numbers the next release without asking |
| `--dry-run` | Reads everything, reports what a run would do, and writes nothing |
| `--json` | Writes each step as a line of JSON |
| `--defer-open` | Moves what the milestone still holds open to the next minor release's milestone, or out of every milestone where that one is not open |
| `--no-wait` | Reports a workflow still running rather than waiting for it |
| `--approve-notes <digest>` | Approves the notes, and any deferred items, the digest was taken from |
| `--publish <sha>` | Approves publishing at the commit named, or closing the milestone of a release already published there |

With no terminal, a run stops at the first approval it needs and names the flags that give it, so a person reads the notes before passing them back.

| **Exit** | **Means** |
|---|---|
| `0` | The run finished or nothing was left to do, and where the version bump is still owed, the last line says so |
| `1` | A command or a read failed |
| `2` | An argument the command does not take |
| `10` | A check blocks the release, or open items keep the milestone of a published one open |
| `11` | An approval is needed |
| `12` | What was approved has since moved |
| `13` | The version is released, and a later step failed or the next version was refused |
| `75` | The run waits on GitHub, or a rehearsal passed, and either way it can be run again |

`mise release` moves no `date-released` in `CITATION.cff`, which is edited by hand.

## Labels

Each issue and pull request takes the label of every domain or shared concern its work touches, beside `🐞 bug` where the work repairs a defect and `🔬 discovery` where it ends in a finding. GitHub sorts each merged pull request into a release's notes under the first of its labels in the order `.github/release.yml` gives, and `.github/labels.toml` declares every label below:

| **Label** | **Covers** |
|---|---|
| `🐞 bug` | Wrong output or a broken run in any domain |
| `🦜 cli` | The command line |
| `🧱 config` | The settings model and the Hamilton graph every domain reads |
| `🪶 controller` | The drones' murmuration controller and its response to fire |
| `🔬 discovery` | Work that ends in a finding rather than a change to the code |
| `📚 docs` | The README and the docs site |
| `🌪️ environment` | The WRF-SFIRE fields and the physics that moves the flock |
| `🌡️ metrics` | The measured properties of the flock and their calibration |
| `🧰 tooling` | The packaging, dependencies, workflows, and release |
