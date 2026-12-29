"""
Pins `thermur_core` against the JAX flight it takes the place of, meaning
that one step from the same seed lands every array of the flock within
1e-3 under every candidate of every slot, and that its sky visibility and
autocorrelation time read what the Python statistics read.
"""

from dataclasses    import fields
from emcee.autocorr import function_1d
from numpy         import (
    asarray,
    asfortranarray,
    clip,
    empty,
    exp,
    float64,
    hypot,
    linalg,
    linspace,
    meshgrid,
    newaxis,
    ones,
    where
)
from numpy.random  import default_rng
from numpy.testing import assert_allclose
from pytest        import FixtureRequest, fixture, mark, param, raises
from types         import SimpleNamespace
from xarray        import Dataset

from thermur.controller.components import (
    Anisotropic,
    Centered,
    Centroid,
    Consensus,
    Conserved,
    Constant,
    Cruise,
    Delayed,
    Elastic,
    Fitted,
    HardSphere,
    Home,
    InertialSpin,
    Intrinsic,
    Marginal,
    Metric,
    Nonmutual,
    Overdamped,
    Persistent,
    Projection,
    Quartic,
    Salient,
    Vectorial,
    Weighted,
    White,
    Zig
)
from thermur.controller.schemas import Component, Composite, Flock, SKY_RAYS
from thermur.environment.air    import Air
from thermur.metrics.flight     import Flight, integrated
from thermur.metrics.schemas    import Plan
from thermur.pipeline.settings  import Settings
from thermur_core               import Flights, autocorrelation_s, sky_visibility

CANDIDATES = {
    "cohesion" : (Centered(), Centroid(), Elastic(), Fitted(), Projection()),
    "contact"  : (HardSphere(sphere_m=30.0, weight_m_s2=2.0),),
    "coupling" : (Anisotropic(), Constant(), Metric(), Salient(), Weighted()),
    "heading"  : (
        Consensus(),
        Delayed(),
        Overdamped(),
        InertialSpin(),
        Conserved(),
        Nonmutual(),
        Quartic()
    ),
    "noise"    : (Intrinsic(), Persistent(), Vectorial(), White(), Zig(accel_m_s2=0.1)),
    "roost"    : (Home(height_m=150.0, radius_m=40.0), Centroid()),
    "speed"    : (Cruise(), Marginal(), Cruise(fixed=True))
}
"""
Every candidate each slot takes, the zig's push lowered until the roost's
turn starts zigs at the rim and the roost's disk narrowed until the launch
sits past its free disk.
"""


@fixture(scope="module")
def air() -> Air:
    """
    Builds air whose excess temperature and wind change along every axis
    across the launch, so the lookup reads between the grid's points.
    """
    times, heights, rows, columns = meshgrid(
        [0.0, 10.0],
        linspace(0.0, 400.0, 5),
        linspace(800.0, 1200.0, 6),
        linspace(800.0, 1200.0, 7),
        indexing = "ij"
    )
    axes = ("Time", "height", "south_north", "west_east")
    return Air.from_dataset(
        Dataset(
            {
                "excess" : (axes, (columns - 1000.0) / 10.0 + times),
                "u"      : (axes, (rows - 1000.0) / 100.0),
                "v"      : (axes, heights / 100.0 - times / 10.0),
                "w"      : (axes, (columns - rows) / 400.0)
            },
            coords = {
                "Time"        : [0.0, 10.0],
                "height"      : linspace(0.0, 400.0, 5),
                "south_north" : linspace(800.0, 1200.0, 6),
                "west_east"   : linspace(800.0, 1200.0, 7)
            }
        )
    )


@fixture(scope="module")
def plan() -> Plan:
    """
    Builds the plan of one step of a flock of 40 drones over two seeds,
    keeping that step as the flight's one frame.
    """
    return Plan(
        drones           = 40,
        duration_s       = 0.02,
        frame_every      = 1,
        seed             = 3,
        seeds            = 2,
        settled_s        = 0.0,
        turning_window_s = 0.01
    )


def radio_proxy(
    composite     : Composite,
    lag_s         : float,
    radio_updates : dict[str, float | int]
) -> SimpleNamespace:
    """
    Builds a composite stand-in carrying `lag_s` and `radio_updates` past
    Python's schema checks so the native boundary validates them directly.
    """
    radio = SimpleNamespace(
        **
            {
                "delay_s"      : composite.radio.delay_s,
                "hold_periods" : composite.radio.hold_periods,
                "loss"         : composite.radio.loss,
                "range_m"      : composite.radio.range_m,
                "rate_hz"      : composite.radio.rate_hz,
                "slots"        : composite.radio.slots
            }
            | radio_updates
    )
    return SimpleNamespace(
        cohesion = composite.cohesion,
        contact  = composite.contact,
        coupling = composite.coupling,
        heading  = composite.heading,
        lag_s    = lag_s,
        noise    = composite.noise,
        plant    = composite.plant,
        radio    = radio,
        roost    = composite.roost,
        speed    = composite.speed
    )


def swapped(candidate: Component, slot: str) -> Composite:
    """
    Builds the default composite with `candidate` in `slot`.
    """
    composite = Composite.from_settings(Settings())
    return Composite(
        **{
            field.name: candidate if field.name == slot else getattr(
                composite,
                field.name
            )
            for field in fields(Composite)
        }
    )


@fixture(
    params = [
        param(
            (candidate, slot),
            id    = f"{slot}-{type(candidate).__name__}-{index}",
            marks = mark.xdist_group(
                f"native-{slot}-{type(candidate).__name__}-{index}"
            )
        )
        for slot, candidates in CANDIDATES.items()
        for index, candidate in enumerate(candidates)
    ],
    scope = "module"
)
def stepped(air: Air, plan: Plan, request: FixtureRequest) -> tuple[dict, Flock]:
    """
    Steps the plan's flocks once in compiled code and once in `jax`, under
    the default composite with one candidate in its slot.

    Returns:
        The compiled flight's arrays by name, each led by the turn lane,
        and the `jax` flight's frames.
    """
    composite = swapped(*request.param)
    return (
        Flights(air, composite, plan).flown(plan.frames),
        Flight.reference(air, composite, plan).frames
    )


@mark.parametrize("name", [field.name for field in fields(Flock)])
def test_one_step_lands_within_the_parity_tolerance(
    name    : str,
    stepped : tuple[dict, Flock]
):
    """
    Asserts that the compiled flight, launched from the plan's seed and
    stepped once, lands the array `name` of every seed's flock within 1e-3
    of the `jax` flight.
    """
    flown, expected = stepped
    assert_allclose(flown[name][0], asarray(getattr(expected, name)), atol=1e-3, rtol=0)


def test_autocorrelation_reads_fortran_order_as_c_order():
    """
    Asserts that `autocorrelation_s` reads a Fortran-ordered heading array
    the same way as its C-ordered copy rather than misreading its storage.
    """
    headings = default_rng(5).normal(size=(2, 60, 9, 3))
    fortran  = asfortranarray(headings)
    assert fortran.flags.f_contiguous
    assert not fortran.flags.c_contiguous
    assert_allclose(
        autocorrelation_s(fortran, 0.5),
        autocorrelation_s(headings, 0.5),
        rtol = 1e-12
    )


@mark.parametrize("clouds", [1, 3], ids=["one-cloud", "three-clouds"])
def test_an_empty_cloud_sees_the_whole_sky(clouds: int):
    """
    Asserts that each cloud holding no drone reads a sky visibility of one,
    one value per cloud.
    """
    assert_allclose(
        sky_visibility(
            empty((clouds, 0, 3)),
            3.0,
            0.34,
            SKY_RAYS.astype(float64)
        ),
        ones(clouds)
    )


def test_autocorrelation_reads_what_emcee_reads():
    """
    Asserts that the compiled autocorrelation time of random headings
    matches the one `function_1d` and `integrated` give in Python.
    """
    headings = default_rng(5).normal(size=(2, 60, 9, 3))
    expected = [
        integrated(
            asarray([function_1d(series) for series in seed.reshape(60, -1).T]).mean(0),
            0.5
        )
        for seed in headings - headings.mean(2, keepdims=True)
    ]
    assert_allclose(autocorrelation_s(headings, 0.5), expected, rtol=1e-9)


def test_flights_accepts_minimum_hold_period(air: Air, plan: Plan):
    """
    Asserts that `Flights` accepts the minimum valid `hold_periods` of one
    and flies the plan cleanly.
    """
    proxy = radio_proxy(Composite.from_settings(Settings()), 0.0, {"hold_periods": 1})
    flown = Flights(air, proxy, plan).flown(plan.frames)
    assert flown["positions"].shape == (1, plan.seeds, plan.frames, plan.drones, 3)


def test_flights_validates_required_air_channels(air: Air, plan: Plan):
    """
    Asserts that `Flights` rejects air missing any wind component under
    any coupling, rejects air missing `excess` under `Metric` coupling, and
    accepts air without `excess` under a coupling that does not read it.
    """
    def without(name: str) -> Air:
        keep = [index for index, channel in enumerate(air.names) if channel != name]
        return Air(
            channels = air.channels[asarray(keep)],
            names    = tuple(air.names[index] for index in keep),
            origin   = air.origin,
            spacing  = air.spacing
        )

    constant = swapped(Constant(), "coupling")
    metric   = swapped(Metric(), "coupling")
    for name in ("u", "v", "w"):
        with raises(ValueError, match=name):
            Flights(without(name), constant, plan)

    without_excess = without("excess")
    with raises(ValueError, match="excess"):
        Flights(without_excess, metric, plan)

    flown = Flights(without_excess, constant, plan).flown(plan.frames)
    assert flown["positions"].shape == (1, plan.seeds, plan.frames, plan.drones, 3)


def test_sky_visibility_reads_fortran_order_as_c_order():
    """
    Asserts that `sky_visibility` reads Fortran-ordered `clouds` and `rays`
    arrays the same way as their C-ordered copies, including empty clouds.
    """
    clouds         = default_rng(7).normal(scale=3.0, size=(3, 50, 3))
    rays           = SKY_RAYS.astype(float64)
    fortran_clouds = asfortranarray(clouds)
    fortran_rays   = asfortranarray(rays)
    assert fortran_clouds.flags.f_contiguous
    assert not fortran_clouds.flags.c_contiguous
    assert fortran_rays.flags.f_contiguous
    assert not fortran_rays.flags.c_contiguous

    expected = sky_visibility(clouds, 3.0, 0.34, rays)
    assert_allclose(
        sky_visibility(fortran_clouds, 3.0, 0.34, rays),
        expected,
        rtol = 1e-12
    )
    assert_allclose(
        sky_visibility(clouds, 3.0, 0.34, fortran_rays),
        expected,
        rtol = 1e-12
    )
    assert_allclose(
        sky_visibility(fortran_clouds, 3.0, 0.34, fortran_rays),
        expected,
        rtol = 1e-12
    )
    assert_allclose(
        sky_visibility(asfortranarray(empty((3, 0, 3))), 3.0, 0.34, fortran_rays),
        ones(3)
    )


def test_sky_visibility_reads_the_beer_lambert_sky():
    """
    Asserts that the compiled sky visibility of random clouds matches the
    Beer-Lambert sky laid out by whole-array arithmetic over every pair of
    drones and every ray.
    """
    clouds    = default_rng(7).normal(scale=3.0, size=(3, 50, 3))
    rays      = SKY_RAYS.astype(float64)
    offsets   = clouds[:, newaxis] - clouds[:, :, newaxis]
    distances = linalg.norm(offsets, axis=-1)
    others    = distances > 0
    bearings  = offsets / where(others, distances, 1.0)[..., newaxis]
    hyp       = hypot(distances, 0.34)
    cap       = clip(0.34**2 / (hyp * (hyp + distances)), 1e-12, None)
    depth     = where(
        others[..., newaxis],
        exp(-clip(1.0 - bearings @ rays.T, 0.0, None) / cap[..., newaxis]),
        0.0
    ).sum(2)
    assert_allclose(
        sky_visibility(clouds, 3.0, 0.34, rays),
        exp(-3.0 * depth).mean((1, 2)),
        rtol = 1e-12
    )


@mark.parametrize(
    ("lag_s", "radio_updates"),
    [
        param(0.0, {"delay_s": -0.02}, id="delay-minus-one-lag-zero"),
        param(0.0, {"delay_s": float(2**54)}, id="oversized-delay"),
        param(-0.02, {"delay_s": 0.0}, id="negative-lag"),
        param(0.0, {"rate_hz": 0.0}, id="zero-rate"),
        param(0.0, {"hold_periods": -1}, id="negative-hold"),
        param(0.0, {"hold_periods": 0}, id="zero-hold"),
        param(0.0, {"hold_periods": 2**62, "rate_hz": 25.0}, id="hold-overflow"),
        param(0.0, {"slots": 0}, id="zero-slots")
    ]
)
def test_flights_rejects_invalid_radio_timing(
    air           : Air,
    lag_s         : float,
    plan          : Plan,
    radio_updates : dict[str, float | int]
):
    """
    Asserts that `Flights` raises `ValueError` at the FFI boundary on
    negative delay or lag, oversized delay allocation, non-positive packet
    rate, non-positive or overflowing hold duration, or zero table slots
    rather than panicking or exhausting memory.
    """
    assert plan.step_s == 0.02
    proxy = radio_proxy(Composite.from_settings(Settings()), lag_s, radio_updates)
    with raises(ValueError):
        Flights(air, proxy, plan)


@mark.parametrize(
    ("delay_s", "turn_deg", "message"),
    [
        param(2500.0, 0.0, "Radio history exceeds allocation capacity", id="lane"),
        param(
            1800.0,
            60.0,
            "Radio history across lanes exceeds allocation capacity",
            id = "turn-and-control"
        )
    ]
)
def test_flights_rejects_radio_history_over_the_allocation_limits(
    air      : Air,
    delay_s  : float,
    message  : str,
    plan     : Plan,
    turn_deg : float
):
    """
    Asserts that `Flights` rejects a history larger than 512 MiB in one lane
    or 2 GiB across the turn and control lanes of three seeds.
    """
    assert plan.step_s == 0.02
    course = plan.changed(
        duration_s = 2 * plan.step_s,
        seeds      = 3,
        turn_at_s  = plan.step_s,
        turn_deg   = turn_deg
    )
    # With 40 drones and 7 slots, each step holds 4,784 bytes per lane.
    # The two delays need 570 and 411 MiB per lane, respectively.
    proxy = radio_proxy(
        composite     = Composite.from_settings(Settings()),
        lag_s         = 0.0,
        radio_updates = {"delay_s": delay_s, "slots": 7}
    )
    with raises(ValueError, match=message):
        Flights(air, proxy, course)
