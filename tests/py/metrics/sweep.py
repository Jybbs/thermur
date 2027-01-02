"""
Pins `Sweep`, meaning the flights it holds by size beside each size's
fixed-speed control, the run length its pilot flight sets, the statistics a
norm is set beside, and the slope of each statistic against the size.
"""

from common.drones import short
from numpy         import array, isnan, nan
from numpy.testing import assert_allclose
from pytest        import MonkeyPatch, mark, param, raises
from types         import SimpleNamespace
from xarray        import DataTree, Dataset

from thermur.controller.schemas import Composite
from thermur.metrics.flight     import Flight
from thermur.metrics.norms      import Norms
from thermur.metrics.schemas    import Plan
from thermur.metrics.sweep      import CONTROL, Sweep
from thermur.pipeline.settings  import Settings


def swept(anisotropies: list[list[float]], speeds: dict[int, list[float]]) -> DataTree:
    """
    Builds the tree a sweep of two seeds returns at each size `speeds`
    holds, beside each size's control, each flight reading each statistic
    a norm names that `Sweep.normed` reads as it stands a thousandth of
    the size on the first seed and a hundredth more on the second, the
    group speed `speeds` holds at the size, the neighbor anisotropy by rank
    `anisotropies` holds, and one statistic no norm names, each size keeping
    its drones and its length.
    """
    return DataTree.from_dict(
        {
            path: Dataset(
                {
                    name: ("seed", array([size / 1000, size / 1000 + 0.01]))
                    for name in Norms.shipped().root
                    if name not in {"anisotropy_rank", "speed_by_size"}
                }
                | {
                    "fragments"           : ("seed", array([1.0, 2.0])),
                    "group_speed_m_s"     : ("seed", array(speed)),
                    "neighbor_anisotropy" : (("seed", "rank"), array(anisotropies))
                },
                attrs  = {"drones": size, "duration_s": size / 10},
                coords = {"rank": [1, 2, 3]}
            )
            for size, speed in speeds.items()
            for path in (str(size), f"{size}/{CONTROL}")
        }
    )


@mark.slow
def test_a_sweep_flies_each_size_beside_its_fixed_speed_control():
    """
    Asserts that a sweep of two sizes holds each size's statistics under the
    size, beside its control holding every drone at the cruise speed, each
    run no longer than the settling plus `longest_s`.
    """
    plan  = short()
    sweep = Sweep(
        longest_s = 1.0,
        pilot_s   = 2.0,
        seeds     = 2,
        sizes     = (9, 12)
    )

    tree = sweep.flown(Composite.from_settings(Settings(plan=plan)), plan)

    assert set(tree.children) == {"12", "9"}
    for size in sweep.sizes:
        node = tree[str(size)]
        assert node.attrs["drones"] == size
        assert plan.settled_s < node.attrs["duration_s"] <= plan.settled_s + 1.0
        assert node.sizes["seed"] == 2
        assert_allclose(node[CONTROL]["group_speed_m_s"], plan.cruise_m_s, rtol=1e-3)


@mark.parametrize("height_m", [None, 150.0, 175.0])
def test_each_size_centers_the_band_for_its_pilot_flight_and_control(
    height_m    : float | None,
    monkeypatch : MonkeyPatch
):
    """
    Asserts that every flight uses the height its flock launches at,
    including a flock raised for clearance, unless the band is set.
    """
    heights = []

    def flown(air: object, composite: Composite, plan: Plan) -> SimpleNamespace:
        """
        Records the roost's height and returns a pilot of zero relaxation.
        """
        heights.append((plan.drones, composite.roost.height_m))
        return SimpleNamespace(
            autocorrelation_s = array([0.0]),
            rearrangement_s   = array([0.0]),
            still_statistics  = Dataset()
        )

    monkeypatch.setattr(Flight, "flown", flown)
    settings  = Settings(roost={"height_m": height_m})
    sweep     = Sweep(sizes=(100, 2000, 3000))
    composite = Composite.from_settings(settings)
    if height_m is None:
        sweep.flown(composite, settings.plan, follow_launch=True)
    else:
        sweep.flown(composite, settings.plan)

    assert heights == [
        (size, Plan(drones=size).height_m if height_m is None else height_m)
        for size in sweep.sizes
        for _ in range(3)
    ]


def test_a_departure_reads_its_jackknife_error_over_the_seeds():
    """
    Asserts that `departed` reads how far each statistic `estimated` reads
    sits from its norm beside the jackknife standard error over the seeds,
    which for a mean across seeds is the sample deviation over the root of
    the count, so polarizations of 0.70, 0.72, and 0.74 sit 0.24 from the
    starlings' 0.96 with an error of 0.02 over the root of three.
    """
    normed = Sweep.normed(
        swept([[0.9, 0.6, 0.2]] * 2, {10: [9.0, 10.0], 100: [10.0, 12.0]})
    )
    polarizations = normed.isel(seed=[0, 1, 0]).assign(
        polarization = (("size", "seed"), [[0.70, 0.72, 0.74]] * 2)
    )

    departed = Sweep.departed(polarizations).sel(statistic="polarization")

    assert_allclose(departed["departure"], 0.24)
    assert_allclose(departed["error"], 0.02 / 3**0.5)


def test_a_pilot_reading_no_relaxation_still_flies_the_pilot_s_length(
    monkeypatch: MonkeyPatch
):
    """
    Asserts that a size whose pilot integrates both relaxation times to zero
    flies `pilot_s` past the settling rather than the settling alone.
    """
    plan = short()
    monkeypatch.setattr(
        Flight,
        "flown",
        lambda air, composite, run: SimpleNamespace(
            autocorrelation_s = array([0.0]),
            rearrangement_s   = array([0.0]),
            still_statistics  = Dataset()
        )
    )

    tree = Sweep(pilot_s=3.0, sizes=(9,)).flown(
        Composite.from_settings(Settings(plan=plan)),
        plan
    )

    assert tree["9"].attrs["duration_s"] == plan.settled_s + 3.0


def test_a_run_spans_its_share_of_the_slower_relaxation_time(monkeypatch: MonkeyPatch):
    """
    Asserts that a size whose pilot reads an autocorrelation time of 1 s
    and a rearrangement time of 5 s flies `spans` of the slower past the
    settling.
    """
    plan = short()
    monkeypatch.setattr(
        Flight,
        "flown",
        lambda air, composite, run: SimpleNamespace(
            autocorrelation_s = array([1.0]),
            rearrangement_s   = array([5.0]),
            still_statistics  = Dataset()
        )
    )

    tree = Sweep(pilot_s=3.0, sizes=(9,), spans=2.0).flown(
        Composite.from_settings(Settings(plan=plan)),
        plan
    )

    assert tree["9"].attrs["duration_s"] == plan.settled_s + 10.0


@mark.parametrize(
    ("dropped", "name"),
    [
        param((10, 100), "wave_speed_m_s", id="at-every-size"),
        param((100,), "wave_speed_m_s", id="at-one-size"),
        param((100,), "neighbor_anisotropy", id="read-off-at-one-size")
    ]
)
def test_a_tree_missing_a_statistic_a_norm_reads_is_refused(
    dropped : tuple[int, ...],
    name    : str
):
    """
    Asserts that `normed` refuses flights holding no statistic for a norm,
    or none a norm's statistic is read off, at any size, naming the first
    size missing it, rather than comparing the composites on the norms left
    or reading a size missing one as unmeasured.
    """
    tree = swept([[0.9, 0.6, 0.2]] * 2, {10: [9.0, 11.0], 100: [10.0, 10.5]})

    with raises(
        KeyError,
        match = rf"flights of {dropped[0]} drones hold no \['{name}'\]"
    ):
        Sweep.normed(
            tree.map_over_datasets(
                lambda table: (
                    table.drop_vars(name) if table.attrs.get("drones") in dropped
                    else table
                )
            )
        )


def test_a_statistic_growing_as_a_power_of_the_size_reads_that_power():
    """
    Asserts that a statistic growing as the square root of the size reads a
    slope of one half with no error, leaving out a seed it was not measured
    on, while a statistic negative on any seed reads no slope.
    """
    tree = DataTree.from_dict(
        {
            str(size): Dataset(
                {
                    "grown"  : ("seed", array([size**0.5, size**0.5, nan])),
                    "signed" : ("seed", array([1.0, -1.0, 1.0]))
                },
                attrs = {"drones": size}
            )
            for size in (10, 100, 1000)
        }
    )

    slopes = Sweep.slopes(tree)

    assert list(slopes.statistic.values) == ["grown"]
    assert_allclose(slopes.slope, [0.5])
    assert_allclose(slopes.error, [0.0], atol=1e-12)


def test_a_tree_reads_its_sizes_in_ascending_order_by_flight():
    """
    Asserts that `sized` reads a tree holding its sizes largest first in
    ascending order, each the composite's statistics by default and the
    control's under `CONTROL`.
    """
    tree = DataTree.from_dict(
        {
            path: Dataset({"read": ("seed", array([value]))}, attrs={"drones": size})
            for size in (100, 10)
            for path, value in ((str(size), size), (f"{size}/{CONTROL}", -size))
        }
    )

    assert {size: table.read.item() for size, table in Sweep.sized(tree).items()} == {
        10  : 10.0,
        100 : 100.0
    }
    assert list(Sweep.sized(tree, CONTROL)) == [10, 100]
    assert Sweep.sized(tree, CONTROL)[10].read.item() == -10.0


@mark.parametrize(
    ("anisotropies", "rank"),
    [
        param(
            [[0.9, 0.6, 0.2]] * 2,
            3 - (1 / 3 - 0.2) / 0.4,
            id = "falling-past-a-third"
        ),
        param([[0.3, 0.2, 0.1]] * 2, nan, id="starting-under-a-third"),
        param([[nan, 0.6, 0.2]] * 2, nan, id="missing-before-the-crossing"),
        param([[0.9, 0.6, 0.4]] * 2, nan, id="never-falling-to-a-third"),
        param(
            [[0.9, 0.2, 0.2], [0.9, 0.6, 0.2]],
            2 + (0.4 - 1 / 3) / 0.2,
            id = "read-off-the-mean"
        )
    ]
)
def test_the_estimates_read_the_mean_anisotropy_and_every_flight_s_speed(
    anisotropies : list[list[float]],
    rank         : float
):
    """
    Asserts that `estimated` reads the rank where the neighbor anisotropy
    averaged across seeds first falls to a third, interpolated between
    the two ranks about it, and none where it starts there, misses a rank
    before it, or never gets there, so seeds falling at ranks 1.81 and 2.67
    read 2.33 rather than their mean, beside the rank correlation of every
    flight's group speed with the size, 0.30 where the seeds' alone read 1
    and -0.5, and the mean across seeds of each statistic a flight reads.
    """
    estimated = Sweep.estimated(
        Sweep.normed(
            swept(
                anisotropies = anisotropies,
                speeds       = {10: [9.0, 10.0], 100: [10.0, 12.0], 1000: [11.0, 9.5]}
            )
        )
    )

    assert list(estimated.data_vars) == list(Norms.shipped().root)
    assert_allclose(estimated["anisotropy_rank"], [rank] * 3)
    assert_allclose(estimated["speed_by_size"], 0.30317, rtol=1e-5)
    assert_allclose(estimated["polarization"], [0.015, 0.105, 1.005])


def test_a_tree_reads_the_statistics_a_norm_is_set_beside_by_size_and_seed():
    """
    Asserts that `normed` keeps of the composite's flights every statistic
    the shipped norms name and each one a norm's statistic is read off in
    its place, and no other, by size in ascending order and by seed, leaving
    out the control's flights and the attributes each size keeps.
    """
    normed = Sweep.normed(
        swept([[0.9, 0.6, 0.2]] * 2, {10: [11.0, 9.0], 100: [10.0, 10.5]})
    )

    assert list(normed.data_vars) == [
        Sweep.read_off.get(name, name) for name in Norms.shipped().root
    ]
    assert normed["polarization"].dims == ("size", "seed")
    assert normed["neighbor_anisotropy"].dims == ("size", "seed", "rank")
    assert normed["size"].values.tolist() == [10, 100]
    assert_allclose(normed["polarization"], [[0.01, 0.02], [0.1, 0.11]])
    assert_allclose(normed["group_speed_m_s"], [[11.0, 9.0], [10.0, 10.5]])
    assert normed.attrs == {}


@mark.parametrize(
    ("autocorrelation_s", "rearrangement_s", "past_settling_s"),
    [
        param([nan, 4.0], [nan, nan], 8.0, id="no-rearrangement"),
        param([nan, nan], [nan, 4.0], 8.0, id="no-autocorrelation"),
        param([nan, nan], [nan, nan], 3.0, id="neither")
    ]
)
def test_undefined_pilot_times_do_not_set_the_run_length(
    autocorrelation_s : list[float],
    monkeypatch       : MonkeyPatch,
    past_settling_s   : float,
    rearrangement_s   : list[float]
):
    """
    Asserts that a relaxation time no seed of the pilot measures stays
    undefined, and leaves the run length to the time measured, or to
    `pilot_s` where neither is.
    """
    plan  = short()
    times = {
        "autocorrelation_s" : array(autocorrelation_s),
        "rearrangement_s"   : array(rearrangement_s)
    }
    monkeypatch.setattr(
        Flight,
        "flown",
        lambda air, composite, run: SimpleNamespace(
            **times,
            still_statistics = Dataset()
        )
    )
    tree = Sweep(pilot_s=3.0, sizes=(8,), spans=2.0).flown(
        Composite.from_settings(Settings(plan=plan)),
        plan
    )
    assert tree["8"].attrs["duration_s"] == plan.settled_s + past_settling_s
    assert [isnan(tree["8"].attrs[name]) for name in times] == [
        isnan(read).all() for read in times.values()
    ]
