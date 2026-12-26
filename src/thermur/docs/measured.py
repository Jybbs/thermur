"""
Holds `measured`, which reads the means and standard errors the charts on
The Interaction Rules draw out of the coupling and heading trials a run
saved, `merged`, which lays them over the trials already written, `swept`,
which reads those The Flock in Still Air draws out of the sweep a run saved,
and `MEASURED` and `STILL_AIR`, the files the `docs:measure` task writes
them into.
"""

from collections.abc import Mapping
from json            import loads
from math            import isnan
from numpy           import flatnonzero, interp, isfinite
from pathlib         import Path
from scipy.stats     import spearmanr
from xarray          import DataArray, Dataset, open_dataset, open_datatree

from thermur.metrics.norms  import Norms
from thermur.metrics.sweep  import CONTROL, Sweep
from thermur.metrics.trials import Trial, summarized

MEASURED = Path("docs/.vitepress/lib/measured/trials.json")
"""
The file the charts read the trials' means from, relative to the clone's
root.
"""

STILL_AIR = MEASURED.with_name("still-air.json")
"""
The file the still-air page's figures read the sweep's means from,
relative to the clone's root.
"""

DIGITS = 4
"""
The decimal places each mean and standard error keeps.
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


def measured(run: Path) -> dict[str, dict[str, object]]:
    """
    Reads the polarization each coupling rule holds under each condition and
    the share of each turn each heading rule carries to the farthest drones,
    out of whichever of the two trial tables the run at `run` saved, leaving
    what each condition sets to the file `mise render` writes from `Trial`.

    Args:
        run: The run's folder under `data/runs/`, holding the
             `coupling_trial.nc` or `heading_trial.nc` that `thermur fly
             coupling_trial heading_trial` saves.

    Returns:
        Each rule's mean and standard error across seeds by condition,
        under the name of the trial's slot. One finite reading supplies
        the mean alone. Where a rule has no finite reading, both fields
        are `None`. Under `flown_under`, by slot, what each table records
        its trial flew under.
    """
    flown  = {}
    found  = {}
    trials = {trial.slot: trial for trial in Trial.listed()}
    for slot, statistic in {
        "coupling" : "polarization",
        "heading"  : "turn_reach"
    }.items():
        path = run / f"{trials[slot].name}.nc"
        if not path.exists():
            continue

        with open_dataset(path) as table:
            found[slot] = tabled(
                summary = summarized(
                    table[statistic].dropna("condition", how="all").astype("float64")
                ).round(DIGITS)
            )
            if "flown_under" in table.attrs:
                flown[slot] = loads(table.attrs["flown_under"])

    return found | ({"flown_under": flown} if flown else {})


def merged(
    kept : Mapping[str, dict[str, object]],
    read : Mapping[str, dict[str, object]]
) -> dict[str, dict[str, object]]:
    """
    Lays the trials `read` holds over the ones `kept` holds, so a run that
    flew one trial leaves the other's figures in place.

    Returns:
        Both sets of figures, each trial's `flown_under` record going with
        its figures, so a trial `read` replaces without a record keeps none.
    """
    return {**kept, **read} | {
        "flown_under": {
            slot: record
            for slot, record in kept.get("flown_under", {}).items()
            if slot not in read
        } | read.get("flown_under", {})
    }


def nullable(value: float) -> float | None:
    """
    Leaves `value` as it is, or `None` where it is `nan`, which JSON holds
    no literal for.
    """
    return None if isnan(value) else value


def summarized_point(size: int, values: DataArray) -> dict[str, int | float | None]:
    """
    Summarizes one statistic's values across seeds at `size`, recording its
    mean, its standard error where at least two seeds contributed, and its
    count of contributing seeds.
    """
    summary = summarized(values).round(DIGITS)
    return {
        "error" : nullable(float(summary["error"])),
        "mean"  : nullable(float(summary["mean"])),
        "seeds" : int(summary["seeds"]),
        "size"  : size
    }


def swept(run: Path) -> dict[str, object]:
    """
    Reads each statistic's mean, standard error, and contributing seed count
    across seeds at each size of the sweep a run saved, for the composite
    and for its fixed-speed control, beside each size's run length, total
    seeds, and pilot relaxation times, the settings the sweep flew under,
    `None` where it was saved without them, each norm `Norms` declares,
    each statistic's slope against the size on logarithmic axes, the rank
    correlation of the group speed with the size across every flight, and
    the anisotropy of each rank by flight and size that `anisotropic` reads.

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
                name: nullable(round(float(value), DIGITS))
                for name, value in table.attrs.items()
                if name != "drones"
            } | {"seeds": int(table.sizes["seed"])}
            for size, table in flocking.items()
        },
        "settings"   : {name: kept.item() for name, kept in tree.attrs.items()} or None,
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
                flight: [summarized_point(size, table[size][name]) for size in sizes]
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
