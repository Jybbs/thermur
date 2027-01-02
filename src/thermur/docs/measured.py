"""
Holds `measured`, which reads the means and standard errors the charts on
The Interaction Rules draw out of the coupling and heading trials a run
saved, `swept`, which reads those The Flock in Still Air draws out of the
sweep a run saved, `trended`, which reads the rank correlation of the group
speed with the flock size where the flights define one, and `MEASURED` and
`STILL_AIR`, the files the `docs:measure` task writes them into.
"""

from collections.abc import Sequence
from numpy           import asarray, flatnonzero, interp, isfinite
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
            values  = table[f"{kind}_anisotropy"]
            counts  = values.count("seed")
            summary = summarized(values)
            errors  = summary["error"].where(counts >= 2)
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
                "error" : [nullable(float(value)) for value in errors.round(
                    DIGITS
                ).values],
                "mean"  : [nullable(float(value)) for value in means.round(DIGITS)],
                "rank"  : rank,
                "seeds" : counts.values.tolist(),
                "above" : bool(means[0] > third) if isfinite(means[0]) else None
            }

    return found


def measured(run: Path) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    """
    Reads the polarization each coupling rule holds under each condition
    and the share of each turn each heading rule carries to the farthest
    drones, out of the trial tables the run at `run` saved, leaving what
    each condition sets to the file `mise render` writes from `Trial`.

    Args:
        run: The run's folder under `data/runs/`, holding the
             `coupling_trial.nc` and `heading_trial.nc` that `thermur fly
             coupling_trial heading_trial` saves.

    Returns:
        Each rule's mean and standard error across seeds by condition,
        under the name of the trial's slot.
    """
    trials = {trial.slot: trial for trial in Trial.listed()}
    return {
        slot: tabled(
            summary = summarized(
                (
                    open_dataset(run / f"{trials[slot].name}.nc")[statistic]
                    .dropna("condition", how="all")
                    .astype("float64")
                )
            ).round(DIGITS)
        )
        for slot, statistic in {
            "coupling" : "polarization",
            "heading"  : "turn_reach"
        }.items()
    }


def nullable(value: float) -> float | None:
    """
    Keeps finite values and maps undefined results to JSON null.
    """
    return value if isfinite(value) else None


def summarized_point(size: int, values: DataArray) -> dict[str, int | float | None]:
    """
    Summarizes one statistic's values across seeds at `size`, recording its
    mean, its standard error where at least two seeds contributed, and its
    count of contributing seeds.
    """
    count   = int(values.count("seed"))
    summary = summarized(values).round(DIGITS)
    return {
        "error" : nullable(float(summary["error"])) if count >= 2 else None,
        "mean"  : nullable(float(summary["mean"])),
        "seeds" : count,
        "size"  : size
    }


def swept(run: Path) -> dict[str, object]:
    """
    Reads each statistic's mean, standard error, and contributing seed count
    across seeds at each size of the sweep a run saved, for the composite
    and for its control, beside each size's run length, total seeds, and
    pilot relaxation times with their contributing counts, the settings
    the sweep recorded, each norm `Norms` declares, each statistic's slope
    against the size on logarithmic axes, the rank correlation of the group
    speed with the size that `trended` reads across every flight, and the
    anisotropy of each rank by flight and size that `anisotropic` reads. A
    sweep saved before its settings were recorded reads `None` for them, a
    slope that is undefined is left out, and a slope whose standard error is
    undefined reads `None` for the error.

    Args:
        run: The run's folder under `data/runs/`, holding the `sweep.nc`
             that `thermur fly sweep` saves.
    """
    with open_datatree(run / "sweep.nc") as tree:
        tree.load()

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
    return {
        "anisotropy" : {flight: anisotropic(table) for flight, table in tables.items()},
        "norms"      : Norms.shipped().model_dump(mode="json"),
        "runs"       : {
            str(size): {
                name: int(value) if name.endswith("_seeds")
                else nullable(round(float(value), DIGITS))
                for name, value in table.attrs.items()
                if name != "drones"
            } | {"seeds": int(table.sizes["seed"])}
            for size, table in flocking.items()
        },
        "settings"   : {
            name: asarray(value).item() for name, value in tree.attrs.items()
        } or None,
        "sizes"      : sizes,
        "slopes"     : {
            name: {"error": nullable(fit["error"]), "slope": fit["slope"]}
            for name, fit in (
                Sweep.slopes(tree)
                     .round(DIGITS)
                     .to_dataframe()
                     .to_dict("index")
                     .items()
            )
            if isfinite(fit["slope"])
        },
        "speed_by_size" : trended(
            flights = [
                (size, float(value))
                for size, table in flocking.items()
                for value in table["group_speed_m_s"].values
            ]
        ),
        "statistics"    : {
            str(name): {
                flight: [summarized_point(size, table[size][name]) for size in sizes]
                for flight, table in tables.items()
            }
            for name, variable in flocking[sizes[0]].data_vars.items()
            if variable.dims == ("seed",)
        }
    }


def tabled(summary: Dataset) -> dict[str, dict[str, dict[str, float]]]:
    """
    Lays `summary` out by candidate and then by condition, each entry
    holding every variable `summary` carries.
    """
    return {
        str(candidate): {
            str(condition): {
                name: float(variable.sel(candidate=candidate, condition=condition))
                for name, variable in summary.data_vars.items()
            }
            for condition in summary.condition.values
        }
        for candidate in summary.candidate.values
    }


def trended(flights: Sequence[tuple[int, float]]) -> dict[str, float] | None:
    """
    Reads the Spearman rank correlation of the group speed with the flock
    size across `flights`, each a size beside the group speed one flight
    measured, leaving out a flight whose speed is `nan`.

    Returns:
        The coefficient under `rho` and its two-sided p-value under `p`, or
        `None` where the correlation or its p-value is undefined, as it is
        across fewer than two sizes, across equal speeds, and across two
        flights.
    """
    columns = list(zip(*(pair for pair in flights if isfinite(pair[1])), strict=True))
    if not columns or any(len(set(column)) < 2 for column in columns):
        return None

    ranked = spearmanr(*columns)
    trend  = {
        "p"   : round(float(ranked.pvalue), DIGITS),
        "rho" : round(float(ranked.statistic), DIGITS)
    }
    return trend if all(map(isfinite, trend.values())) else None
