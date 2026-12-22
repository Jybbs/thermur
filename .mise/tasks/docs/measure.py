#!/usr/bin/env -S uv run --exact --locked
# MISE alias       = "measure"
# MISE description = "Write the means the site's charts draw, out of a run"
# USAGE arg "<run>" help="A run under data/runs holding trials or a sweep"
"""
Writes the means and standard errors `thermur.docs.measured` reads out of
the coupling and heading trials a run saved into the file the charts on The
Interaction Rules draw from, those it reads out of the sweep a run saved
into the file The Flock in Still Air draws from, and what it reads out of
a run's fire sweep into the file The Escape From Fire draws from, as the
`docs:measure` task, printing each path it wrote.
"""

from json    import dumps
from pathlib import Path
from sys     import argv

from thermur.docs.measured import (
    ESCAPE,
    MEASURED,
    STILL_AIR,
    escaped,
    measured,
    swept
)


def main():
    """
    Writes the trials of the run the first argument names into `MEASURED`
    where the run saved them, its sweep into `STILL_AIR` where it saved one,
    and its fire sweep into `ESCAPE` where it saved one, printing each path
    written, and exits on a run that saved none of them.
    """
    run   = Path(argv[1])
    saved = [
        (path, read, indent)
        for path, read, table, indent in (
            (MEASURED, measured, "coupling_trial.nc", 2),
            (STILL_AIR, swept, "sweep.nc", 2),
            (ESCAPE, escaped, "fire_sweep.nc", None)
        )
        if (run / table).exists()
    ]
    if not saved:
        raise SystemExit(f"{run} holds neither a trial nor a sweep")
    for path, read, indent in saved:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(
            dumps(read(run), indent=indent, separators=None if indent else (",", ":"))
            + "\n",
            encoding = "utf-8"
        )
        print(path)


if __name__ == "__main__":
    main()
