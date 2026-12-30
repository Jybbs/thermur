#!/usr/bin/env -S uv run --exact --locked
# MISE alias       = "measure"
# MISE description = "Write the measurements the site reports from a run"
# USAGE arg "<run>" help="A run with trials, a sweep, or held-out scores"
"""
Writes the means and standard errors `thermur.docs.measured` reads out of
the coupling and heading trials a run saved into the file the charts on
The Interaction Rules draw from, and those it reads out of the sweep a run
saved into the file The Flock in Still Air draws from, as the `docs:measure`
task, beside the held-out scores on The Escape From Fire, printing each path
it wrote.
"""

from json    import dumps
from pathlib import Path
from sys     import argv

from thermur.docs.measured import HELD_OUT, MEASURED, STILL_AIR, held_out_scores, measured, swept


def main():
    """
    Writes the trials of the run the first argument names into `MEASURED`
    where the run saved them, and its sweep into `STILL_AIR` where it
    saved one, beside its held-out scores in `HELD_OUT`, printing each path
    written.
    """
    run   = Path(argv[1])
    saved = [
        (path, read)
        for path, read, table in (
            (MEASURED, measured, "coupling_trial.nc"),
            (STILL_AIR, swept, "sweep.nc"),
            (HELD_OUT, held_out_scores, "held_out_spread.nc")
        )
        if (run / table).exists()
    ]
    if not saved:
        raise SystemExit(f"{run} holds no trials, sweep, or held-out scores")
    for path, read in saved:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(dumps(read(run), indent=2) + "\n", encoding="utf-8")
        print(path)


if __name__ == "__main__":
    main()
