"""
Declares the fire data's Hamilton steps, meaning the WRF-SFIRE output the
settings name, or the dataset the parametric threat builds where they name
none, and the air a flight samples from it with the fire and without.
"""

from contextlib import closing
from hamilton.function_modifiers import cache

from thermur.environment.air   import Air
from thermur.environment.wrf   import WrfOutput
from thermur.pipeline.settings import Settings


def air(environment_digest: str, wrf_output: WrfOutput) -> Air:
    """
    Lays out the output's channels on the uniform grid a flight samples.
    """
    return wrf_output.air


def quiet_air(
    environment_digest : str,
    settings           : Settings,
    wrf_output         : WrfOutput
) -> Air:
    """
    Lays out the air the output's winds blow through with no fire.

    Raises:
        ValueError: Where the settings name no simulation and the parametric
                    threat's front heats the median of the crop.
    """
    if settings.simulation is None:
        wrf_output.check_crop(settings.threat)
    return wrf_output.quiet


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
