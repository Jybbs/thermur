"""
Holds `measured`, which reads out of the trials a run saved the means and
standard errors the charts on The Interaction Rules draw and the record
that page's figures and verdicts rest on, `merged`, which lays them over
the trials already written, `swept`, which reads what The Flock in Still
Air draws out of the sweep a run saved, and `MEASURED` and `STILL_AIR`, the
files the `docs:measure` task writes them into.
"""

from collections.abc import Mapping
from json            import loads
from math            import isnan
from numpy           import flatnonzero, interp, isfinite, where
from pathlib         import Path
from scipy.stats     import spearmanr
from xarray          import DataArray, Dataset, open_dataset, open_datatree

from thermur.metrics.norms  import Norms
from thermur.metrics.sweep  import CONTROL, Sweep
from thermur.metrics.trials import REFERENCE, Trial, summarized

MEASURED = Path("docs/.vitepress/lib/measured/trials.json")
"""
The file the charts read the trials' means from, relative to the clone's
root, which also holds the record of each trial.
"""

STILL_AIR = MEASURED.with_name("still-air.json")
"""
The file the still-air page's figures read the sweep's means from,
relative to the clone's root.
"""

DIGITS = 4
"""
The decimal places each reading, mean, and standard error keeps.
"""


def anisotropic(tables: dict[int, Dataset]) -> dict[str, dict[str, dict[str, object]]]:
    """
    Reads, at each size, the mean and standard error across seeds of the
    squared projection of the motion on the eigenvector of each rank's
    smallest eigenvalue, for the flock and for its uniform null, beside the
    rank where each mean first falls to a third, interpolated between the
    two ranks about it.

    Returns:
        By size and then by `neighbor` and `uniform`, the `error` and the
        `mean` by rank, and the `rank` that crossing reads, `None` where the
        mean starts at or under a third, a preceding rank is missing,
        or it never falls to a third. A sweep saved before these readings
        has no entry. Each rank carries its count of contributing seeds,
        an error only where at least two seeds contributed, and `above`
        records whether the first mean exceeds a third before rounding.
    """
    third = 1 / 3
    found = {}
    for size, table in tables.items():
        if "neighbor_anisotropy" not in table and "uniform_anisotropy" not in table:
            continue

        found[str(size)] = {}
        for kind in ("neighbor", "uniform"):
            summary = summarized(table[f"{kind}_anisotropy"])
            means   = summary["mean"].values
            under   = flatnonzero(means <= third)
            rank    = None
            if under.size and under[0] and isfinite(means[:under[0]]).all():
                pair = [under[0], under[0] - 1]
                rank = round(
                    float(interp(third, means[pair], table["rank"].values[pair])),
                    DIGITS
                )
            found[str(size)][kind] = {
                "error" : [nullable(float(value)) for value in summary["error"].round(
                    DIGITS
                ).values],
                "mean"  : [nullable(float(value)) for value in means.round(DIGITS)],
                "rank"  : rank,
                "seeds" : summary["seeds"].values.tolist(),
                "above" : bool(means[0] > third) if isfinite(means[0]) else None
            }

    return found


def finite_conditions(values: DataArray) -> DataArray:
    """
    Keeps each condition with a finite reading on any flight, marking
    nonfinite readings as missing before rounding or summarizing them.
    """
    return (
        values.astype("float64")
              .where(isfinite)
              .dropna("condition", how="all")
    )


def measured(run: Path) -> dict[str, dict[str, object]]:
    """
    Reads out of each trial table the run at `run` saved the record
    `recorded` lays out, beside the polarization each coupling rule holds
    under each condition and the share of each turn each heading rule
    carries to the farthest drones, leaving what each condition sets to the
    file `mise render` writes from `Trial`.

    Args:
        run: The run's folder under `data/runs/`, holding the `*_trial.nc`
             table `thermur fly` saves for each trial step it names.

    Returns:
        The mean and standard error across seeds of each coupling and heading
        rule by condition, under the name of the trial's slot. One finite
        reading supplies the mean alone. Where a rule has no finite reading,
        both fields are `None`. Beside them, by section and then by slot,
        each part of each trial's record.
    """
    charted = {"coupling": "polarization", "heading": "turn_reach"}
    found   = {}
    for trial in Trial.listed():
        path = run / f"{trial.name}.nc"
        if not path.exists():
            continue

        with open_dataset(path) as table:
            if trial.slot in charted and charted[trial.slot] in table:
                values            = finite_conditions(table[charted[trial.slot]])
                found[trial.slot] = tabled(summarized(values).round(DIGITS))
            for section, value in recorded(table, trial).items():
                found.setdefault(section, {})[trial.slot] = value

    return found


def merged(
    kept : Mapping[str, dict[str, object]],
    read : Mapping[str, dict[str, object]]
) -> dict[str, dict[str, object]]:
    """
    Lays the trials `read` holds over the ones `kept` holds, so a run that
    flew one trial leaves the others' figures in place.

    Returns:
        Both sets of figures, each chart summary and each part of a trial's
        record going with the trial, so a trial `read` replaces without one
        keeps none of it.
    """
    sections = ("favored", "flown_under", "log_likelihood", "readings")
    replaced = set(read).difference(sections).union(
        *(read.get(name, {}) for name in sections)
    )
    records = {
        name: {
            slot: held
            for slot, held in kept.get(name, {}).items()
            if slot not in replaced
        } | read.get(name, {})
        for name in sections
    }
    retained = {name: held for name, held in kept.items() if name not in replaced}
    return {
        name: held
        for name, held in ({**retained, **read} | records).items()
        if name not in sections or held
    }


def nullable(value: float) -> float | None:
    """
    Leaves `value` as it is, or `None` where it is `nan`, which JSON holds
    no literal for.
    """
    return None if isnan(value) else value


def recorded(table: Dataset, trial: Trial) -> dict[str, object]:
    """
    Reads what the figures and the verdict of `trial` rest on out of its
    `table`.

    Returns:
        Under `readings`, each statistic a measure of the trial reads, beside
        the polarization and the number of fragments, by candidate and then
        by condition, one value per seed, and per rank within a seed where
        the statistic has ranks, leaving out a condition no flight read.
        Under `favored`, the candidates `Trial.favored` keeps on the table's
        readings, whatever verdict the table saved. A comparison requires
        the reference, all trial conditions, and every measured statistic.
        Under `log_likelihood`, each drift's on each candidate's replayed
        flight, and under `flown_under`, what the trial flew under, each
        only where the table holds it.
    """
    wanted = {measure.statistic for measure in trial.measures}
    found  = {
        "readings": {
            name: {
                str(candidate): {
                    str(condition): rounded(
                        values = values.sel(candidate=candidate, condition=condition)
                    )
                    for condition in values.condition.values
                }
                for candidate in values.candidate.values
            }
            for name in sorted(wanted | {"fragments", "polarization"})
            if name in table
            for values in [
                finite_conditions(table[name]).transpose(
                    "candidate",
                    "condition",
                    "seed",
                    ...
                )
            ]
        }
    }
    if (
        wanted.issubset(table.data_vars)
        and REFERENCE               in table.candidate.values
        and trial.conditions.keys() <= set(table.condition.values)
    ):
        kept             = trial.favored(table.sel(condition=list(trial.conditions)))
        found["favored"] = kept.candidate.values[kept.values].tolist()

    if "log_likelihood" in table:
        models = table.model.values.tolist()
        found["log_likelihood"] = {
            str(candidate): dict(
                zip(
                    models,
                    rounded(
                        values = (
                            table.log_likelihood.sel(candidate=candidate)
                                 .astype("float64")
                        )
                    ),
                    strict = True
                )
            )
            for candidate in table.candidate.values
        }

    if "flown_under" in table.attrs:
        found["flown_under"] = loads(table.attrs["flown_under"])

    return found


def rounded(values: DataArray) -> list:
    """
    Lays `values` out as nested lists to `DIGITS` places, `None` wherever a
    value is not finite, which JSON holds no literal for.
    """
    return where(isfinite(values), values.round(DIGITS), None).tolist()


def swept(run: Path) -> dict[str, object]:
    """
    Reads each statistic's mean and standard error across seeds at each
    size of the sweep a run saved, for the composite and for its fixed-speed
    control, beside each size's run length and pilot relaxation times,
    each norm `Norms` declares, each statistic's slope against the size on
    logarithmic axes, the rank correlation of the group speed with the size
    across every flight, and the anisotropy of each rank by flight and size
    that `anisotropic` reads.

    Args:
        run: The run's folder under `data/runs/`, holding the `sweep.nc`
             that `thermur fly sweep` saves.
    """
    tree   = open_datatree(run / "sweep.nc")
    tables = {
        flight: {
            size: table.astype("float64")
            for size, table in (
                Sweep.sized(tree, None if flight == "flocking" else flight)
                     .items()
            )
        }
        for flight in ("flocking", CONTROL)
    }
    sizes    = list(tables["flocking"])
    flocking = tables["flocking"]
    speeds   = [
        (size, float(value))
        for size, table in flocking.items()
        for value in table["group_speed_m_s"].values
    ]
    ranked = spearmanr(*zip(*speeds, strict=True))
    return {
        "anisotropy" : {flight: anisotropic(table) for flight, table in tables.items()},
        "norms"      : Norms.shipped().model_dump(mode="json"),
        "runs"       : {
            str(size): {
                name: round(float(value), DIGITS)
                for name, value in table.attrs.items()
                if name != "drones"
            }
            for size, table in flocking.items()
        },
        "sizes"      : sizes,
        "slopes"     : (
            Sweep.slopes(tree)
                 .round(DIGITS)
                 .to_dataframe()
                 .to_dict("index")
        ),
        "speed_by_size" : {
            "p"   : round(float(ranked.pvalue), DIGITS),
            "rho" : round(float(ranked.statistic), DIGITS)
        },
        "statistics"    : {
            str(name): {
                flight: [
                    {"size": size} | {
                        key: nullable(float(summary[key]))
                        for key in ("error", "mean")
                    }
                    for size in sizes
                    for summary in [summarized(table[size][name]).round(DIGITS)]
                ]
                for flight, table in tables.items()
            }
            for name, variable in flocking[sizes[0]].data_vars.items()
            if variable.dims == ("seed",)
        }
    }


def tabled(summary: Dataset) -> dict[str, dict[str, dict[str, float | None]]]:
    """
    Lays `summary` out by candidate and then by condition, each entry
    holding the mean and its standard error, `None` where either is `nan`.
    """
    return {
        str(candidate): {
            str(condition): {
                name: nullable(
                    value = float(
                        summary[name].sel(candidate=candidate, condition=condition)
                    )
                )
                for name in ("error", "mean")
            }
            for condition in summary.condition.values
        }
        for candidate in summary.candidate.values
    }
