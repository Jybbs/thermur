"""
Pins `measured`, meaning the summary by rule and condition it reads out of
the trial tables a run saved, and `swept`, the summary by statistic, flight,
and size it reads out of the sweep a run saved.
"""

from json    import dumps
from numpy   import array, nan
from pathlib import Path
from xarray  import DataTree, Dataset

from thermur.docs.measured   import anisotropic, measured, swept
from thermur.docs.still_air  import StillAir, SweepSettings
from thermur.metrics.schemas import Plan
from thermur.metrics.sweep   import CONTROL, Sweep
from thermur.metrics.trials  import REFERENCE


def test_a_constant_group_speed_leaves_the_rank_correlation_unset(tmp_path: Path):
    """
    Asserts that a group speed equal at every seed of two sizes writes the
    rank correlation and its p-value as `None`.
    """
    DataTree.from_dict(
        {
            path: Dataset(
                {
                    "group_speed_m_s" : ("seed", array([9.0, 9.0])),
                    "wave_speed_m_s"  : ("seed", array([float(size), nan]))
                },
                attrs = {"drones": size, "duration_s": 30.0} if path == str(
                    size
                ) else {}
            )
            for size in (10, 100)
            for path in (str(size), f"{size}/{CONTROL}")
        }
    ).to_netcdf(tmp_path / "sweep.nc")

    assert swept(tmp_path)["speed_by_size"] == {"p": None, "rho": None}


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
            assert summary["speed_by_size"] == {"p": None, "rho": None}
            assert "Spearman" not in sweep.group_speed
            assert "constant" not in sweep.group_speed
        else:
            assert summary["slopes"]["wave_speed_m_s"] == {"error": None, "slope": 1.0}
            assert "a slope of $`1.00`$," in sweep.turning_wave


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
    settings = Sweep(pilot_seeds=3, spans=7.0).settings(Plan(settled_s=5.0))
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
