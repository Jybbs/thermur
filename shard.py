"""
Flies one shard of the still-air sweep: the sizes named, both flights each,
or one size's composite flight or control flight alone, exactly as
Sweep.flown flies them, and writes the nodes to the path named.

    shard.py <out> both <size>...
    shard.py <out> composite|fixed <size>
"""

from dataclasses import replace
from pathlib     import Path
from sys         import argv

from thermur.controller.schemas import Composite
from thermur.environment.air    import Air
from thermur.metrics.flight     import Flight
from thermur.metrics.sweep      import CONTROL, Sweep
from thermur.pipeline.settings  import Settings

out, part, *sizes = argv[1:]
sizes     = tuple(int(size) for size in sizes)
settings  = Settings()
composite = Composite.from_settings(settings)
plan      = settings.plan
Path(out).parent.mkdir(exist_ok=True, parents=True)

if part == "both":
    Sweep(sizes=sizes).flown(composite, plan).to_netcdf(out)
else:
    from xarray import DataTree, Dataset

    sweep, (size,) = Sweep(), sizes
    air   = Air.still()
    fixed = replace(composite, speed=replace(composite.speed, fixed=True))
    sized = plan.changed(drones=size, seeds=sweep.seeds)
    pilot = Flight.flown(
        air,
        composite,
        sized.changed(duration_s=sweep.pilot_s, seeds=sweep.pilot_seeds)
    )
    times = {
        "autocorrelation_s" : float(pilot.autocorrelation_s.mean()),
        "rearrangement_s"   : float(pilot.rearrangement_s.mean())
    }
    run = sized.changed(
        duration_s = sized.settled_s
        + min(max(sweep.spans * max(times.values()), sweep.pilot_s), sweep.longest_s)
    )
    attrs = {"drones": size, "duration_s": run.duration_s, **times}
    if part == "composite":
        node = {str(size): Flight.flown(air, composite, run).still_statistics.assign_attrs(**attrs)}
    else:
        node = {
            str(size)           : Dataset(attrs=attrs),
            f"{size}/{CONTROL}" : Flight.flown(air, fixed, run).still_statistics
        }
    DataTree.from_dict(node).to_netcdf(out)
print(out)
