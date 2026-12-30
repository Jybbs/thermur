"""
Declares the fire data's Hamilton steps, meaning the WRF-SFIRE output the
settings name, or the dataset the parametric threat builds where they name
none, the air a flight samples from it, the fire a setting may be chosen on,
and the output of each held-out window.
"""

from contextlib import closing
from hamilton.function_modifiers import cache

from thermur.environment.air     import Air
from thermur.environment.schemas import Fires
from thermur.environment.wrf     import WrfOutput
from thermur.pipeline.settings   import Settings
from thermur.repo.checkout       import Checkout


def air(environment_digest: str, wrf_output: WrfOutput) -> Air:
    """
    Lays out the output's channels on the uniform grid a flight samples.
    """
    return wrf_output.air


@cache(behavior="recompute")
def chosen_fire(environment_digest: str, settings: Settings) -> Air:
    """
    Builds trial air from the verified bytes or the parametric threat. A
    file replaced after verification cannot change the air of this run.
    """
    contents = Fires().chosen(settings.simulation, root=Checkout.installed().root)
    if contents is None:
        return WrfOutput.from_threat(settings.threat, crop=settings.crop).air

    output = WrfOutput.from_path(contents, crop=settings.crop)
    with output.dataset:
        return output.air


@cache(behavior="recompute")
def held_out_outputs(settings: Settings) -> dict[str, WrfOutput]:
    """
    Opens each held-out window the clone holds, by its simulation, cropped
    as `wrf_output` crops an output and again on every run.
    """
    return {
        name: WrfOutput.from_fetched(window, crop=settings.crop)
        for name, window in Fires().windows.items()
    }


@cache(behavior="recompute")
def wrf_output(settings: Settings) -> WrfOutput:
    """
    Opens the output the settings name, cropped before any other field
    loads, loads the cropped fields into memory, and closes the file, or
    wraps the dataset the threat builds, again on every run, since the cache
    reads the path of a file rather than what the file holds.
    """
    output = WrfOutput.from_settings(settings)
    with closing(output.dataset):
        output.dataset.load()
    return output
