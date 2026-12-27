"""
Declares the flight's Hamilton steps, meaning the reference flight the
settings describe, its frames and its statistics as saved tables, one step
per open slot flying the slot's candidates against that reference on a fire
a setting may be chosen on, the sweep of flock sizes through still air, and
the statistics of the flights through the held-out fires beside their spread
across those fires.
"""

from hamilton.function_modifiers import parameterize, value
from pathlib import Path
from xarray  import DataTree, Dataset

from thermur.controller.schemas import Composite
from thermur.environment.air    import Air
from thermur.environment.wrf    import WrfOutput
from thermur.metrics.flight     import Flight
from thermur.metrics.held_out   import HeldOut
from thermur.metrics.sweep      import Sweep
from thermur.metrics.trials     import Trial
from thermur.pipeline.settings  import Settings


def flight(
    air            : Air,
    composite      : Composite,
    metrics_digest : str,
    settings       : Settings
) -> Flight:
    """
    Flies the flock the settings describe through the air.
    """
    return Flight.flown(air, composite, settings.plan)


def frames(flight: Flight, metrics_digest: str) -> Dataset:
    """
    Lays the flight's kept frames out as a table.
    """
    return flight.dataset


def held_out_spread(held_out_statistics: Dataset, metrics_digest: str) -> Dataset:
    """
    Sets each statistic's standard deviation across the held-out fires
    beside its standard error across seeds.
    """
    return HeldOut.spread(held_out_statistics)


def held_out_statistics(
    composite        : Composite,
    held_out_outputs : dict[str, WrfOutput],
    metrics_digest   : str,
    settings         : Settings
) -> Dataset:
    """
    Flies the flock at the head of each held-out fire's front.
    """
    return HeldOut().flown(composite, held_out_outputs, settings.plan)


def statistics(flight: Flight, metrics_digest: str) -> Dataset:
    """
    Lays the flight's statistics out as a table.
    """
    return flight.statistics


@parameterize(
    **{trial.name: {"trial": value(trial)} for trial in Trial.listed()}
)
def flown_trial(
    air            : Air,
    chosen_fire    : Path | None,
    composite      : Composite,
    metrics_digest : str,
    settings       : Settings,
    trial          : Trial
) -> Dataset:
    """
    Flies one open slot's candidates against the reference, on a fire a
    setting may be chosen on.
    """
    return trial.flown(
        air,
        composite,
        settings.plan,
        follow_launch = settings.roost.height_m is None
    )


def sweep(composite: Composite, metrics_digest: str, settings: Settings) -> DataTree:
    """
    Flies the composite through still air at each size of the sweep.
    """
    return Sweep().flown(
        composite,
        settings.plan,
        follow_launch = settings.roost.height_m is None
    )
