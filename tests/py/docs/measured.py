"""
Pins `measured`, meaning the summary by rule and condition it reads out of
the trial tables a run saved, and `swept`, the summary by statistic, flight,
and size it reads out of the sweep a run saved.
"""

from json    import dumps, loads
from numpy   import array, nan
from pathlib import Path
from pytest  import mark, param
from xarray  import DataTree, Dataset

from thermur.controller.schemas import Composite
from thermur.docs.measured      import anisotropic, measured, swept, trended
from thermur.docs.still_air     import StillAir, SweepSettings
from thermur.metrics.schemas    import Plan
from thermur.metrics.sweep      import CONTROL, Sweep
from thermur.metrics.trials     import REFERENCE
from thermur.pipeline.settings  import Settings


def test_a_crossing_reads_the_means_before_rounding():
    """
    Asserts that a mean just above a third rounds below it without supplying
    a crossing, and that a later crossing reads its actual rank.
    """
    data = Dataset(
        {
            "neighbor_anisotropy" : (
                ("seed", "rank"),
                array([[0.5, 0.33334, 0.6, 0.2]] * 2)
            ),
            "uniform_anisotropy"  : (
                ("seed", "rank"),
                array([[0.7, 0.5, 0.4, 0.33334]] * 2)
            )
        },
        coords = {"rank": [1, 2, 3, 4]}
    )

    found = anisotropic({100: data})["100"]

    assert found["neighbor"]["rank"] == 3.6667
    assert found["uniform"]["rank"] is None


def test_a_single_seed_contributes_a_mean_without_a_standard_error():
    """
    Asserts that a single seed gives a reading without a spread, two
    identical seeds give zero error, and no seeds give no reading.
    """
    data = Dataset(
        {
            name: (("seed", "rank"), array([[0.7, 0.5, nan], [0.7, nan, nan]]))
            for name in ("neighbor_anisotropy", "uniform_anisotropy")
        },
        coords = {"rank": [1, 2, 3]}
    )

    for sample in anisotropic({10: data})["10"].values():
        assert sample["seeds"] == [2, 1, 0]
        assert sample["mean"] == [0.7, 0.5, None]
        assert sample["error"] == [0.0, None, None]


def test_no_rank_is_inferred_across_missing_data():
    """
    Asserts that a gap before the crossing leaves the rank unread and that a
    sweep saved before ranks were measured contributes no entry.
    """
    data = Dataset(
        {
            name: (("seed", "rank"), array([[0.6, nan, 0.2]] * 2))
            for name in ("neighbor_anisotropy", "uniform_anisotropy")
        },
        coords = {"rank": [1, 2, 3]}
    )

    found = anisotropic({10: Dataset(), 100: data})

    assert set(found) == {"100"}
    assert found["100"]["neighbor"]["rank"] is None
    assert found["100"]["uniform"]["mean"] == [0.6, None, 0.2]
    assert found["100"]["uniform"]["seeds"] == [2, 0, 2]


def test_sparse_sweeps_write_strict_json_and_keep_defined_readings(tmp_path: Path):
    """
    Pins a single size and a two-point fit with no finite uncertainty.
    """
    for sizes in ((10,), (10, 100)):
        DataTree.from_dict(
            {
                path: Dataset(
                    {
                        "group_speed_m_s" : ("seed", array([9.0, 10.0])),
                        "wave_speed_m_s"  : ("seed", array([float(size), nan]))
                    },
                    attrs = {"drones": size, "duration_s": 30.0} if path == str(
                        size
                    ) else {}
                )
                for size in sizes
                for path in (str(size), f"{size}/{CONTROL}")
            }
        ).to_netcdf(tmp_path / "sweep.nc")

        summary = swept(tmp_path)
        sweep   = StillAir.model_validate_json(dumps(summary, allow_nan=False))
        assert "30 s" in sweep.run_summary
        assert "turning wave speed" in sweep.run_summary
        if len(sizes) == 1:
            assert summary["speed_by_size"] is None
            assert "Spearman" not in sweep.group_speed
            assert "constant" not in sweep.group_speed
        else:
            assert summary["slopes"]["wave_speed_m_s"] == {"error": None, "slope": 1.0}
            assert "a slope of $`1.00`$," in sweep.turning_wave


@mark.parametrize(
    ("flights", "trend"),
    [
        param([(10, 9.0), (10, 9.5), (10, 8.0)], None, id="one-size"),
        param([(10, 9.0), (30, 9.0), (100, 9.0)], None, id="equal-speeds"),
        param([(10, 9.0), (30, 8.0)], None, id="two-flights"),
        param([(10, nan), (30, nan)], None, id="no-speed"),
        param(
            [(10, 9.0), (30, nan), (30, 8.0), (100, 7.0)],
            {"p": 0.0, "rho": -1.0},
            id = "three-flights"
        )
    ]
)
def test_a_rank_correlation_is_read_only_where_the_flights_define_one(
    flights : list[tuple[int, float]],
    trend   : dict[str, float] | None
):
    """
    Asserts that `trended` reads no correlation across one size, equal
    speeds, two flights, or no measured speed, each of which leaves the
    coefficient or its p-value undefined, and reads one across three
    measured flights, leaving out the flight whose speed is `nan`.
    """
    assert trended(flights) == trend


@mark.parametrize(
    ("sizes", "speeds", "errors"),
    [
        param((10,), [9.0, 9.5], {}, id="one-size"),
        param((10, 100), [9.0, nan], {"group_speed_m_s": None}, id="two-flights")
    ]
)
def test_a_sweep_defining_no_fit_writes_strict_json_the_page_renders(
    errors   : dict[str, None],
    sizes    : tuple[int, ...],
    speeds   : list[float],
    tmp_path : Path
):
    """
    Asserts that a sweep of one size writes no slope, that one whose two
    sizes each hold one measured flight writes its slope with no standard
    error, and that neither writes a rank correlation, since each is
    undefined there, so what `swept` reads serializes with no `NaN` and
    `StillAir` validates it and renders every region with no `nan`.
    """
    DataTree.from_dict(
        {
            path: Dataset(
                {"group_speed_m_s": ("seed", array(speeds) - size / 100)},
                attrs = {
                    "autocorrelation_s" : 2.0,
                    "drones"            : size,
                    "duration_s"        : 30.0,
                    "rearrangement_s"   : 3.0
                } if path == str(size) else {}
            )
            for size in sizes
            for path in (str(size), f"{size}/{CONTROL}")
        }
    ).to_netcdf(tmp_path / "sweep.nc")

    summary = swept(tmp_path)

    assert {name: fit["error"] for name, fit in summary["slopes"].items()} == errors
    assert summary["speed_by_size"] is None
    assert "nan" not in " ".join(
        StillAir.model_validate(
            loads(dumps(summary, allow_nan=False))
        ).regions.values()
    )


def test_the_sweep_carries_the_settings_its_tree_records(tmp_path: Path):
    """
    Asserts that `swept` reads the settings a sweep's root records, and
    reads none for a sweep saved before its root recorded any.
    """
    flown = {
        "longest_s"   : 600.0,
        "pilot_s"     : 75.0,
        "pilot_seeds" : 3,
        "settled_s"   : 30.0,
        "spacing_m"   : 15.0,
        "spans"       : 10.0
    }
    nodes = {
        path: Dataset(
            {"group_speed_m_s": ("seed", array([9.0, 9.5, 8.0]))},
            attrs = {
                "autocorrelation_s"     : 5.0,
                "autocorrelation_seeds" : 2,
                "drones"                : 10,
                "duration_s"            : 630.0,
                "rearrangement_s"       : nan,
                "rearrangement_seeds"   : 0
            } if path == "10" else {}
        )
        for path in ("10", f"10/{CONTROL}")
    }
    (tmp_path / "recorded").mkdir()
    (tmp_path / "unrecorded").mkdir()
    DataTree.from_dict({"/": Dataset(attrs=flown)} | nodes).to_netcdf(
        tmp_path / "recorded" / "sweep.nc"
    )
    DataTree.from_dict(nodes).to_netcdf(tmp_path / "unrecorded" / "sweep.nc")

    measured = swept(tmp_path / "recorded")
    assert measured["settings"] == flown
    assert type(measured["runs"]["10"]["autocorrelation_seeds"]) is int
    summary = StillAir.model_validate(measured).run_summary
    assert "Each pilot lasted 75 s over 3 seeds" in summary
    assert "respectively, were 2 and 0 at 10 drones" in summary
    assert swept(tmp_path / "unrecorded")["settings"] is None


def test_the_sweep_counts_contributing_seeds_and_omits_single_seed_error(
    tmp_path: Path
):
    """
    Asserts that `swept` records the finite seed count behind each mean,
    leaves the standard error unset when fewer than two seeds contributed,
    and writes an unread pilot relaxation time, and the settings of a tree
    saved without them, as `None`.
    """
    DataTree.from_dict(
        {
            path: Dataset(
                {
                    "border_density"  : ("seed", array([1.2, nan, nan])),
                    "group_speed_m_s" : ("seed", array([size, size + 1.0, size + 2.0])),
                    "wave_speed_m_s"  : ("seed", array([4.0, 6.0, nan]))
                },
                attrs = {
                    "autocorrelation_s" : 2.0,
                    "drones"            : size,
                    "duration_s"        : 30.0,
                    "rearrangement_s"   : nan
                } if path == str(size) else {}
            )
            for size in (10, 100)
            for path in (str(size), f"{size}/{CONTROL}")
        }
    ).to_netcdf(tmp_path / "sweep.nc")

    summary = swept(tmp_path)

    legacy = StillAir.model_validate(summary)
    assert "border reads 1.20 across 1 of the 3 seeds" in legacy.spacing
    assert "border density at 100 drones (1)" in legacy.run_summary
    assert summary["settings"] is None
    assert summary["runs"]["10"] == {
        "autocorrelation_s" : 2.0,
        "duration_s"        : 30.0,
        "rearrangement_s"   : None,
        "seeds"             : 3
    }
    assert summary["statistics"]["border_density"]["flocking"][0] == {
        "error" : None,
        "mean"  : 1.2,
        "seeds" : 1,
        "size"  : 10
    }
    assert summary["statistics"]["wave_speed_m_s"]["flocking"][0] == {
        "error" : 0.7071,
        "mean"  : 5.0,
        "seeds" : 2,
        "size"  : 10
    }
    assert summary["statistics"]["group_speed_m_s"]["flocking"][0]["seeds"] == 3


def test_the_sweep_reads_each_statistic_by_flight_and_size(tmp_path: Path):
    """
    Asserts that the sweep's means and standard errors sit by statistic,
    flight, and size, a mean no seed measured written as `None`, beside each
    size's run, the settings the tree carries, the slopes against the size,
    and the rank correlation of the group speed with the size.
    """
    plan     = Plan(settled_s=5.0)
    settings = Sweep(pilot_seeds=3, spans=7.0).settings(
        Composite.from_settings(Settings(plan=plan)),
        plan
    )
    DataTree.from_dict(
        {"/": Dataset(attrs=settings)} | {
            path: Dataset(
                {
                    "group_speed_m_s"     : ("seed", array([size, size + 1.0])),
                    "neighbor_anisotropy" : (
                        ("seed", "rank"),
                        array([[0.5, 0.4, 0.2]] * 2)
                    ),
                    "uniform_anisotropy"  : (
                        ("seed", "rank"),
                        array([[0.3, 0.3, 0.3]] * 2)
                    ),
                    "wave_speed_m_s"      : (
                        "seed",
                        array([nan, nan] if path == str(size) else [3.0, 5.0])
                    )
                },
                coords = {"rank": [1, 2, 3]},
                attrs  = {
                    "autocorrelation_s" : 2.0,
                    "drones"            : size,
                    "duration_s"        : 30.0,
                    "rearrangement_s"   : 3.0
                } if path == str(size) else {}
            )
            for size in (10, 100)
            for path in (str(size), f"{size}/{CONTROL}")
        }
    ).to_netcdf(tmp_path / "sweep.nc")

    summary = swept(tmp_path)

    assert summary["settings"]["spans"] == 7.0
    assert summary["settings"] == settings
    assert SweepSettings.model_validate(summary["settings"]).pilot_seeds == 3
    assert summary["sizes"] == [10, 100]
    assert summary["runs"]["100"] == {
        "autocorrelation_s" : 2.0,
        "duration_s"        : 30.0,
        "rearrangement_s"   : 3.0,
        "seeds"             : 2
    }
    assert summary["statistics"]["group_speed_m_s"]["flocking"][1] == {
        "error" : 0.3536,
        "mean"  : 100.5,
        "seeds" : 2,
        "size"  : 100
    }
    assert summary["statistics"]["wave_speed_m_s"]["flocking"][0]["seeds"] == 0
    assert summary["statistics"]["wave_speed_m_s"][CONTROL][0] == {
        "error" : 0.7071,
        "mean"  : 4.0,
        "seeds" : 2,
        "size"  : 10
    }
    assert summary["anisotropy"]["flocking"]["100"] == {
        "neighbor" : {
            "above" : True,
            "error" : [0.0] * 3,
            "rank"  : 2.3333,
            "seeds" : [2] * 3,
            "mean"  : [0.5, 0.4, 0.2]
        },
        "uniform"  : {
            "above" : False,
            "error" : [0.0] * 3,
            "mean"  : [0.3] * 3,
            "rank"  : None,
            "seeds" : [2] * 3
        }
    }
    assert set(summary["slopes"]) == {"group_speed_m_s"}
    assert summary["speed_by_size"]["rho"] == 0.8944


def test_the_trials_read_by_slot_rule_and_condition(tmp_path: Path):
    """
    Asserts that a condition its statistic never measured drops out,
    that each rule's mean and standard error across seeds sit under the
    condition's name, and that nothing beside the rules is read.
    """
    for name, statistic, conditions in (
        ("coupling_trial", "polarization", ["dense", "middle", "sparse"]),
        ("heading_trial", "turn_reach", ["large", "small", "spontaneous"])
    ):
        values = array([[[0.5, 0.7], [0.4, 0.4], [float("nan")] * 2]] * 2)
        if name == "coupling_trial":
            values[:, 2] = 0.2
        Dataset(
            {statistic: (("candidate", "condition", "seed"), values)},
            coords = {"condition": conditions, "candidate": [REFERENCE, "other"]}
        ).to_netcdf(tmp_path / f"{name}.nc")

    trials = measured(tmp_path)

    assert {slot: set(rules) for slot, rules in trials.items()} == {
        "coupling" : {"other", REFERENCE},
        "heading"  : {"other", REFERENCE}
    }
    assert trials["coupling"]["other"]["sparse"] == {
        "error" : 0.0,
        "mean"  : 0.2
    }
    assert trials["heading"][REFERENCE] == {
        "large" : {"error": 0.0707, "mean": 0.6},
        "small" : {"error": 0.0, "mean": 0.4}
    }
