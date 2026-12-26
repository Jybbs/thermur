#!/usr/bin/env -S uv run --exact --locked
# MISE alias       = "measure"
# MISE description = "Write the means the site's charts draw, out of a run"
# USAGE arg "<run>" help="A run under data/runs holding the trials or the sweep"
"""
Writes what `thermur.docs.measured` reads out of the trials a run saved
into the file the charts on The Interaction Rules draw from, keeping what
it holds of a trial the run did not fly, and the means and standard errors
it reads out of the sweep a run saved into the file The Flock in Still Air
draws from, as the `docs:measure` task, printing each path it wrote.
"""

from json    import dumps, loads
from pathlib import Path
from sys     import argv

from thermur.docs.measured  import MEASURED, STILL_AIR, measured, merged, swept
from thermur.metrics.trials import Trial


def main():
    """
    Writes each trial the run the first argument names saved into
    `MEASURED`, and its sweep into `STILL_AIR` where it saved one, printing
    each path written, and exits on a run that saved neither.
    """
    run   = Path(argv[1])
    saved = [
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
