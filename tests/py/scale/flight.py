"""
Pins `Flight` at the largest scale the suite flies, 1,000 drones through the
five minutes the rules page reads.
"""

from numpy  import asarray, linalg
from pytest import mark

from thermur.controller.schemas import Composite
from thermur.environment.wrf    import WrfOutput
from thermur.metrics.flight     import Flight
from thermur.pipeline.settings  import Settings


@mark.slow(1000 * 300)
def test_a_flight_of_1000_drones_keeps_every_drone_over_the_roost():
    """
    Asserts that every drone of a flight of 1,000 drones through five
    minutes, under the composite whose roost band sits at that plan's launch
    height, sits within the roost's radius of its center and above the
    ground at every kept frame.
    """
    settings = Settings(
        plan = Settings().plan.changed(drones=1000, duration_s=300.0)
    )
    flown = Flight.flown(
        WrfOutput.from_settings(settings).air,
        Composite.from_settings(settings),
        settings.plan
    )
    roost = Settings().roost
    spots = asarray(flown.frames.positions)

    assert (
        linalg.norm(spots[..., :2] - asarray(roost.center_m), axis=-1) <= roost.radius_m
    ).all()
    assert (spots[..., 2] >= 0).all()
