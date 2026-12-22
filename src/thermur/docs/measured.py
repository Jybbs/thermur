"""
Holds `measured`, which reads the means and standard errors the charts on
The Interaction Rules draw out of the coupling and heading trials a run
saved, `swept`, which reads those The Flock in Still Air draws out of the
sweep a run saved, `escaped`, which reads the statistics and the recorded
flight The Escape From Fire draws out of the fire sweep a run saved, and
`MEASURED`, `STILL_AIR`, and `ESCAPE`, the files the `docs:measure` task
writes them into.
"""

from math        import isnan
from numpy       import concatenate, flatnonzero, interp, isfinite
from pathlib     import Path
from scipy.stats import spearmanr
from xarray      import Dataset, open_dataset, open_datatree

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

ESCAPE = MEASURED.with_name("escape.json")
"""
The file the escape page's view reads the fire sweep's statistics and
recorded flight from, relative to the clone's root.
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


def escaped(run: Path) -> dict[str, object]:
    """
    Reads what the escape page's view draws out of the fire sweep a run
    saved, meaning at each approach speed the mean and standard error across
    seeds of each statistic of the fire and thermal flights beside the first
    seed's recording of both.

    Args:
        run: The run's folder under `data/runs/`, holding the
             `fire_sweep.nc` that `thermur fly fire_sweep` saves.

    Returns:
        The flock's `drones` and `seeds`, the front's `anomaly_k` and
        `edge_m`, the `frame_s` between kept frames and the `track_s`
        between kept positions, and each speed under `speeds`, each path
        holding its `track` by kept position as one flat run of east
        position, height, and alarm state for each drone.
    """
    table  = open_dataset(run / "fire_sweep.nc")
    speeds = []
    for speed in table.speed_m_s.values:
        swept_speed = table.sel(speed_m_s=speed)
        fire        = swept_speed.sel(condition="fire")
        paths       = {
            path: reading(
                names = ["end_polarization", "end_radius_m", "excess_k"],
                table = swept_speed.sel(condition=path)
            ) | replayed(swept_speed.sel(path=path))
            for path in ("fire", "thermal")
        }
        speeds.append(
            {"speed_m_s": float(speed)}
            | reading(["firing_pulses", "front_speed_m_s"], fire)
            | paths
        )

    return {
        "anomaly_k" : table.attrs["anomaly_k"],
        "drones"    : int(table.attrs["drones"]),
        "edge_m"    : table.attrs["edge_m"],
        "frame_s"   : round(float(table.time_s[0]), DIGITS),
        "seeds"     : table.sizes["seed"],
        "speeds"    : speeds,
        "track_s"   : round(float(table.track_s[0]), DIGITS)
    }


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
    Leaves `value` as it is, or `None` where it is `nan`, which JSON holds
    no literal for.
    """
    return None if isnan(value) else value


def reading(names: list[str], table: Dataset) -> dict[str, dict[str, float | None]]:
    """
    Reads each statistic of `names` as its mean and standard error across
    the seeds that measured it beside their count, each `None` where no
    seed did.
    """
    found = {}
    for name in names:
        values      = table[name].astype("float64")
        summary     = summarized(values)
        found[name] = {
            key: nullable(round(float(summary[key]), DIGITS))
            for key in ("error", "mean")
        } | {"seeds": int(values.count())}

    return found


def replayed(table: Dataset) -> dict[str, list]:
    """
    Lays one flight's recording out as the lists the view replays, positions
    and radii in whole meters.
    """
    placed = (
        table.track_m.isel(axis=[0, 2])
             .values.round()
             .astype(int)
    )
    states = table.track_state.values.astype(int)[..., None]
    return {
        name: (
            table[name].values.round()
                       .astype(int)
                       .tolist()
        )
        for name in ("alarmed", "center_x_m", "firing", "radius_m")
    } | {
        "track": (
            concatenate([placed, states], axis=-1)
            .reshape(len(placed), -1)
            .tolist()
        )
    }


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
                        key: nullable(float(value))
                        for key, value in (
                            summarized(table[size][name])
                            .round(DIGITS)
                            .data_vars.items()
                        )
                    }
                    for size in sizes
                ]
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
