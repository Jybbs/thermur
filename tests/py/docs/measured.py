"""
Pins `measured`, meaning the summary by rule and condition it reads out of
the trial tables a run saved, and `swept`, the summary by statistic, flight,
and size it reads out of the sweep a run saved.
"""

from numpy   import array, nan
from pathlib import Path
from pytest  import raises
from xarray  import DataTree, Dataset

from thermur.docs.measured       import anisotropic, held_out_scores, measured, swept
from thermur.environment.schemas import Fires
from thermur.metrics.sweep       import CONTROL
from thermur.metrics.trials      import REFERENCE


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


def test_the_fire_scores_keep_their_paths_and_both_kinds_of_spread(tmp_path: Path):
    """
    Asserts that the recorded figures are read by name, the individual
    drones stay in the run while their summary across each seed is read, a
    missing error stays blank, and a run on the sample cannot supply the
    held-out table.
    """
    table = Dataset(
        {
            "excess_k"  : (("condition", "figure"), [[1.0, 2.0, 3.0], [nan, 1.0, 2.0]]),
            "hot_max_s" : (("condition", "figure"), [[0.5, 4.0, 1.5], [0.0, 0.0, 0.0]]),
            "hot_s"     : (("condition", "figure", "drone"), [[[0.0]] * 3] * 2),
            "spacing_m" : ("figure", [4.0, 5.0, 6.0])
        },
        coords = {
            "condition" : ["fire", "quiet"],
            "figure"    : ["error", "mean", "deviation"]
        },
        attrs = {
            "drones"     : 100,
            "seed"       : 8,
            "seeds"      : 4,
            "duration_s" : 120.0,
            "fires"      : list(Fires().windows)
        }
    )
    path = tmp_path / "held_out_spread.nc"
    table.to_netcdf(path)

    assert held_out_scores(tmp_path) == {
        "drones"     : 100,
        "seed"       : 8,
        "seeds"      : 4,
        "duration_s" : 120.0,
        "scores"     : {
            "excess_k"  : {"fire": [2.0, 3.0, 1.0], "quiet": [1.0, 2.0, None]},
            "hot_max_s" : {"fire": [4.0, 1.5, 0.5], "quiet": [0.0, 0.0, 0.0]}
        }
    }
    table.assign_attrs(fires=[Fires().sample.simulation]).to_netcdf(path)
    with raises(ValueError, match="held-out set"):
        held_out_scores(tmp_path)


def test_the_sweep_reads_each_statistic_by_flight_and_size(tmp_path: Path):
    """
    Asserts that the sweep's means and standard errors sit by statistic,
    flight, and size, a mean no seed measured written as `None`, beside each
    size's run, the slopes against the size, and the rank correlation of the
    group speed with the size.
    """
    DataTree.from_dict(
        {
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
                    "wave_speed_m_s"      : ("seed", array([nan, nan]))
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

    assert summary["sizes"] == [10, 100]
    assert summary["runs"]["100"] == {
        "autocorrelation_s" : 2.0,
        "duration_s"        : 30.0,
        "rearrangement_s"   : 3.0
    }
    assert summary["statistics"]["group_speed_m_s"]["flocking"][1] == {
        "error" : 0.3536,
        "mean"  : 100.5,
        "size"  : 100
    }
    assert summary["statistics"]["wave_speed_m_s"][CONTROL][0]["mean"] is None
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
