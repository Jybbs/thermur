#!/usr/bin/env -S uv run --exact --locked
# MISE alias       = "measure"
# MISE description = "Write the means the site's charts draw, out of a run"
# USAGE arg "<run>" help="A run under data/runs or still-air.json from b3daca941804"
"""
Writes what `thermur.docs.measured` reads out of the trials a run saved
into the file the charts on The Interaction Rules draw from, keeping what
it holds of a trial the run did not fly, and the means and standard errors
it reads out of the sweep a run saved into the file The Flock in Still Air
draws from, as the `docs:measure` task, printing each path it wrote. The
original still-air archive supplies errors where the seed counts are known.
"""

from hashlib import sha256
from json    import dumps, loads
from math    import sqrt
from pathlib import Path
from sys     import argv

from thermur.docs.measured  import DIGITS, MEASURED, STILL_AIR, measured, merged, swept
from thermur.metrics.sweep  import CONTROL
from thermur.metrics.trials import Trial


def archived(path: Path) -> dict[str, object]:
    """
    Converts the population errors in the original sweep at b3daca941804
    once. Its digest excludes later sweeps and already converted errors.

    The run description records the flock's two exceptions at ten drones.
    For the control, each completed flight supplies a convex hull for
    extent, a radio graph for connectivity, and neighbor distances for
    spacing. Seven neighbors leave the rearrangement denominator positive
    even at ten drones. Speed averages bounded velocities, and polarization
    keeps a zero velocity as a zero heading.
    """
    digest = "d8118ef88f2f9b357dfe79b4cf47254126f95c71c532180f376457e3755bc136"
    source = path.read_bytes()
    if sha256(source).hexdigest() != digest:
        raise SystemExit("Expected the original still-air.json from b3daca941804")

    sweep    = loads(source)
    counts   = {("border_density", 10): 2, ("wave_speed_m_s", 10): 9}
    complete = {
        "connected", "extent_m", "group_speed_m_s", "polarization",
        "rearrangement_s", "spacing_m"
    }
    for name, flights in sweep["statistics"].items():
        for flight, points in flights.items():
            if flight == CONTROL and name not in complete:
                continue
            for point in points:
                seeds          = counts.get((name, point["size"]), 10)
                factor         = sqrt(seeds / (seeds - 1))
                point["error"] = round(point["error"] * factor, DIGITS)

    return sweep


def main():
    """
    Writes each trial the run the first argument names saved into
    `MEASURED`, and its sweep into `STILL_AIR` where it saved one, printing
    each path written, and exits on a run that saved neither. A file names
    the original sweep archive.
    """
    run   = Path(argv[1])
    saved = [(STILL_AIR, archived)] if run.is_file() else [
        (path, read)
        for path, read, tables in (
            (MEASURED, measured, tuple(f"{trial.name}.nc" for trial in Trial.listed())),
            (STILL_AIR, swept, ("sweep.nc",))
        )
        if any((run / table).exists() for table in tables)
    ]
    if not saved:
        raise SystemExit(f"{run} holds neither a trial nor a sweep")
    for path, read in saved:
        found = read(run)
        if path == MEASURED and path.exists():
            found = merged(loads(path.read_text(encoding="utf-8")), found)

        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(dumps(found, indent=2) + "\n", encoding="utf-8")
        print(path)


if __name__ == "__main__":
    main()
