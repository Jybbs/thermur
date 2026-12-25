"""
Pins `FireHead`, meaning that the launch and the roost move to the fire
head, that a flock held in air of known values scores the heat, the dose,
the warm seconds, the rising air, and the time outside the data those values
give, and that the sample's air and the air with no fire are flown over the
same seeds, both paths scored in the fire's air.
"""

from common.declarations import PACKAGED
from common.drones       import flock_of, short, small
from equinox             import tree_at
from numpy               import arange, asarray, broadcast_to, full, inf, ones
from numpy.testing       import assert_allclose
from pytest              import MonkeyPatch, fixture, mark, raises
from xarray              import Dataset

from thermur.controller.schemas import Composite
from thermur.environment.air    import Air
from thermur.environment.wrf    import WrfOutput
from thermur.metrics.fire_head  import FireHead
from thermur.metrics.flight     import Flight
from thermur.pipeline.settings  import Settings

pytestmark = mark.reads(*PACKAGED)

DRONES = 12
"""
The size of the flock `short` flies.
"""

FRAMES = 20
"""
The kept frames of a flight of `short`, 0.1 s apart.
"""


def banded(**values: float | list[float]) -> Air:
    """
    Builds air over the heights 0, 50, and 100 m, each channel holding one
    value at every height or one value per height.
    """
    return Air.from_dataset(
        Dataset(
            {
                name: (
                    Air.axes,
                    ones((2, 3, 2, 2))
                    * broadcast_to(asarray(value, dtype=float), (3,))[:, None, None]
                )
                for name, value in values.items()
            },
            coords = {
                "Time"        : [0.0, 100.0],
                "height"      : [0.0, 50.0, 100.0],
                "south_north" : [0.0, 4000.0],
                "west_east"   : [0.0, 4000.0]
            }
        )
    )


def held(composite: Composite, heights: dict[int, float] | None = None) -> Flight:
    """
    Builds a flight of the flock lying along the course, 10 m apart at 50
    m and flying east, every frame the same, where `heights` sets a drone's
    height.
    """
    positions         = full((2, FRAMES, DRONES, 3), 50.0)
    positions[..., 0] = 1000.0 + 10.0 * arange(DRONES)
    positions[..., 1] = 1000.0
    for drone, height in (heights or {}).items():
        positions[:, :, drone, 2] = height

    velocities         = full((2, FRAMES, DRONES, 3), 0.0)
    velocities[..., 0] = 10.0
    return Flight(
        composite = composite,
        frames    = flock_of(positions, velocities),
        plan      = short()
    )


@fixture(scope="module")
def composite() -> Composite:
    """
    Reads the default composite from the settings.
    """
    return Composite.from_settings(Settings())


def test_a_drone_above_the_band_is_outside_the_data(composite: Composite):
    """
    Asserts that a drone above the top of the band counts toward the share
    outside the data and takes no dose, no warm seconds, and no share of the
    scores it is left out of, and flies in a group of its own.
    """
    air = banded(excess=2.0, temperature=330.0, w=4.0)

    scores = FireHead().scored(air, held(composite, {0: 101.0}))

    assert_allclose(scores.outside_share, 1 / DRONES)
    assert_allclose(scores.heat_k, 2.0, rtol=1e-6)
    assert_allclose(scores.dose_k_s.isel(drone=0), 0.0)
    assert_allclose(scores.hot_s.isel(drone=0), 0.0)
    assert_allclose(scores.hot_share, (DRONES - 1) / DRONES)
    assert_allclose(scores.rising_share, 1.0)
    assert_allclose(scores.largest_share, (DRONES - 1) / DRONES)
    assert_allclose(scores.polarization, 1.0)


def test_a_drone_warm_for_part_of_its_flight_counts_as_ever_warm(composite: Composite):
    """
    Asserts that a drone climbing into warm air halfway through the flight
    reads a second there and counts toward the share that ever flies there.
    """
    air     = banded(excess=0.0, temperature=[300.0, 300.0, 330.0], w=0.0)
    flight  = held(composite)
    climbed = tree_at(
        lambda kept: kept.frames.positions,
        flight,
        flight.frames.positions.at[:, FRAMES // 2 :, 0, 2].set(100.0)
    )

    scores = FireHead().scored(air, climbed)

    assert_allclose(scores.hot_s.isel(drone=0), 1.0, rtol=1e-6)
    assert_allclose(scores.hot_share, 1 / DRONES)


def test_a_fire_head_outside_the_air_is_refused():
    """
    Asserts that the default fire head, which the sample covers, is refused
    over the smaller ground the parametric threat covers, naming the
    setting.
    """
    settings = small()
    output   = WrfOutput.from_settings(settings)

    with raises(ValueError, match="set `simulation`"):
        FireHead().flown(
            output.air,
            Composite.from_settings(settings),
            settings.plan,
            output.quiet
        )


def test_a_flock_in_air_of_known_values_scores_them(composite: Composite):
    """
    Asserts that a flock holding one height in air with an excess of 2 K,
    a temperature of 330 K, and a rise of 4 m/s over the plant's descent
    bound reads the excess as its heat, the excess over its two seconds as
    its dose, two seconds in warm air, every drone warm, no time outside the
    data, and one group.
    """
    air = banded(excess=2.0, temperature=330.0, w=4.0)

    scores = FireHead().scored(air, held(composite))

    assert_allclose(scores.heat_k, 2.0, rtol=1e-6)
    assert_allclose(scores.dose_k_s, 4.0, rtol=1e-6)
    assert_allclose(scores.dose_p90_k_s, 4.0, rtol=1e-6)
    assert_allclose(scores.hot_s, 2.0, rtol=1e-6)
    assert_allclose(scores.hot_share, 1.0)
    assert_allclose(scores.hottest_k, 330.0, rtol=1e-6)
    assert_allclose(scores.rising_share, 1.0)
    assert_allclose(scores.outside_share, 0.0)
    assert_allclose(scores.largest_share, 1.0)
    assert_allclose(scores.polarization, 1.0)


def test_a_flock_wholly_above_the_band_scores_no_air(composite: Composite):
    """
    Asserts that a flock flying above the top of the band throughout takes
    no heat, no dose, no warm or rising share, a hottest air of negative
    infinity, and all of its time outside the data.
    """
    air = banded(excess=2.0, temperature=330.0, w=4.0)

    above  = dict.fromkeys(range(DRONES), 500.0)
    scores = FireHead().scored(air, held(composite, above))

    assert_allclose(scores.outside_share, 1.0)
    assert_allclose(scores.heat_k, 0.0)
    assert_allclose(scores.dose_k_s, 0.0)
    assert_allclose(scores.hot_share, 0.0)
    assert_allclose(scores.rising_share, 0.0)
    assert (scores.hottest_k == -inf).all()


def test_air_under_each_bound_is_not_warm_or_rising(composite: Composite):
    """
    Asserts that air rising at 0.5 m/s under the plant's descent bound is
    not rising faster than it, and that air under the warm limit sets no
    seconds or share.
    """
    air = banded(
        excess      = 0.0,
        temperature = 323.0,
        w           = composite.plant.descent_m_s - 0.5
    )

    scores = FireHead().scored(air, held(composite))

    assert_allclose(scores.rising_share, 0.0)
    assert_allclose(scores.hot_s, 0.0)
    assert_allclose(scores.hot_share, 0.0)


def test_each_frame_reads_the_air_at_its_own_time(composite: Composite):
    """
    Asserts that each frame reads the air at the time it was kept, in air
    whose excess rises by 1 K each second.
    """
    still = banded(excess=0.0)
    air   = tree_at(lambda sky: sky.channels, still, still.channels.at[:, 1].set(100.0))

    assert_allclose(
        FireHead().read(air, held(composite))["excess"],
        broadcast_to(short().times[:, None], (2, FRAMES, DRONES)),
        rtol = 1e-5
    )


def test_the_dose_sums_each_drones_excess_over_its_flight(composite: Composite):
    """
    Asserts that two drones flying 25 m higher in air whose excess rises
    with height read 3 K against the others' 2 K, taking doses of 6 and 4 K
    s, a mean heat over every drone's time, a 90th percentile dose between
    the two within a seed, and a median, 90th percentile, and largest dose
    over both seeds' drones.
    """
    air = banded(excess=[0.0, 2.0, 4.0], temperature=300.0, w=0.0)

    scores = FireHead().scored(air, held(composite, {0: 75.0, 1: 75.0}))

    assert_allclose(scores.dose_k_s.isel(drone=slice(0, 2)), 6.0, rtol=1e-6)
    assert_allclose(scores.dose_k_s.isel(drone=slice(2, None)), 4.0, rtol=1e-6)
    assert_allclose(scores.dose_p90_k_s, 5.8, rtol=1e-6)
    assert_allclose(scores.dose_spread_k_s, [4.0, 6.0, 6.0], rtol=1e-6)
    assert_allclose(scores.heat_k, (10 * 2 + 2 * 3) / DRONES, rtol=1e-6)


def test_the_fire_and_the_air_with_no_fire_are_flown_over_the_same_seeds():
    """
    Asserts that the scores come by the air flown through and by seed, and
    that the default composite, which reads no fire, flies both paths alike,
    so each takes the same heat and dose in the fire's air.
    """
    settings = small()
    output   = WrfOutput.from_settings(settings)

    scores = FireHead(center_m=(160.0, 40.0)).flown(
        output.air,
        Composite.from_settings(settings),
        settings.plan,
        output.quiet
    )

    assert scores.air.values.tolist() == ["fire", "quiet"]
    assert scores.sizes["seed"] == settings.plan.seeds
    assert (scores.heat_k.sel(air="quiet") > 0).any()
    assert_allclose(scores.heat_k.sel(air="quiet"), scores.heat_k.sel(air="fire"))
    assert_allclose(scores.dose_k_s.sel(air="quiet"), scores.dose_k_s.sel(air="fire"))
    assert_allclose(
        scores.polarization.sel(air="fire"),
        scores.polarization.sel(air="quiet")
    )


def test_the_flock_flies_from_the_fire_head_under_the_moved_roost(
    composite   : Composite,
    monkeypatch : MonkeyPatch
):
    """
    Asserts that both flights fly the launch and the roost moved to the fire
    head, through the fire's air and then the air with none, and that both
    are scored in the fire's air.
    """
    head  = FireHead(center_m=(10.0, 20.0))
    fire  = banded(excess=2.0, temperature=330.0, w=0.0)
    quiet = banded(excess=0.0, temperature=300.0, w=0.0)
    flown = []
    monkeypatch.setattr(
        Flight,
        "flown",
        lambda air, housing, launch: flown.append((air, housing, launch)) or held(
            composite = housing
        )
    )

    assert_allclose(
        head.flown(fire, composite, short(), quiet).heat_k,
        2.0,
        rtol = 1e-6
    )

    assert [sky for sky, _, _ in flown] == [fire, quiet]
    assert {housing.roost.center_m for _, housing, _ in flown} == {(10.0, 20.0)}
    assert {launch for _, _, launch in flown} == {head.plan_at(short())}


def test_the_launch_and_the_roost_move_to_the_fire_head(composite: Composite):
    """
    Asserts that the plan keeps its launch height at the new center, and
    that the composite keeps every slot but the roost's center.
    """
    head = FireHead(center_m=(10.0, 20.0))

    moved = head.composite_at(composite)

    assert FireHead().center_m == (1700.0, 5460.0)
    assert head.plan_at(short(center_m=(1.0, 2.0, 30.0))).center_m == (10.0, 20.0, 30.0)
    assert moved.roost.center_m == (10.0, 20.0)
    assert moved.roost.radius_m == composite.roost.radius_m
    assert moved.cohesion is composite.cohesion
