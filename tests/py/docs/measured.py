"""
Pins `measured`, meaning the summary by rule and condition and the record
of each trial it reads out of the trial tables a run saved, and `swept`,
the summary by statistic, flight, and size it reads out of the sweep a run
saved.
"""

from numpy   import array, inf, nan
from pathlib import Path
from pytest  import mark, param
from xarray  import DataTree, Dataset

from thermur.docs.measured   import anisotropic, measured, merged, swept
from thermur.docs.still_air  import SweepSettings
from thermur.metrics.schemas import Plan
from thermur.metrics.sweep   import CONTROL, Sweep
from thermur.metrics.trials  import REFERENCE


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


def test_a_record_holds_each_seed_the_verdict_and_the_replay(tmp_path: Path):
    """
    Asserts that a trial no chart draws keeps each statistic its measures
    read by rule, condition, and seed, and by rank within a seed, with
    `None` wherever a value is not finite, beside the rules the trial keeps
    and each drift's likelihood on each replayed flight.
    """
    Dataset(
        {
            "alignment_by_rank" : (
                ("candidate", "condition", "seed", "rank"),
                array([[[[0.5, 0.4], [nan, 0.2]]], [[[0.3, inf], [0.1, 0.00004]]]])
            ),
            "favored"           : ("candidate", array([False, True])),
            "log_likelihood"    : (
                ("candidate", "model"),
                array([[-5.0, -4.0], [-3.0, nan]])
            ),
            "polarization"      : (
                ("candidate", "condition", "seed"),
                array([[[0.987654, 0.9]], [[nan, 0.8]]])
            )
        },
        coords = {
            "candidate" : [REFERENCE, "salient"],
            "condition" : ["dense"],
            "model"     : [REFERENCE, "salient"]
        }
    ).to_netcdf(tmp_path / "coupling_trial.nc")

    found = measured(tmp_path)

    assert found["readings"]["coupling"] == {
        "alignment_by_rank" : {
            "salient" : {"dense": [[0.3, None], [0.1, 0.0]]},
            REFERENCE : {"dense": [[0.5, 0.4], [None, 0.2]]}
        },
        "polarization"      : {
            "salient" : {"dense": [None, 0.8]},
            REFERENCE : {"dense": [0.9877, 0.9]}
        }
    }
    assert found["favored"] == {"coupling": ["salient"]}
    assert found["log_likelihood"] == {
        "coupling": {
            "salient" : {"salient": None, REFERENCE: -3.0},
            REFERENCE : {"salient": -4.0, REFERENCE: -5.0}
        }
    }


def test_a_run_of_one_trial_reads_it_with_what_it_flew_under(tmp_path: Path):
    """
    Asserts that a run saving the heading trial alone reads that trial, and
    the record its table carries, under `flown_under`.
    """
    Dataset(
        {"turn_reach": (("candidate", "condition", "seed"), array([[[0.5, 0.7]]]))},
        attrs  = {"flown_under": '{"drones": 100}'},
        coords = {"candidate": [REFERENCE], "condition": ["small"]}
    ).to_netcdf(tmp_path / "heading_trial.nc")

    assert measured(tmp_path) == {
        "flown_under" : {"heading": {"drones": 100}},
        "heading"     : {REFERENCE: {"small": {"error": 0.1, "mean": 0.6}}},
        "readings"    : {"heading": {"turn_reach": {REFERENCE: {"small": [0.5, 0.7]}}}}
    }


def test_a_single_seed_contributes_a_mean_without_a_standard_error():
    """
    Asserts that a single seed gives a reading without a spread, two
    identical seeds give zero error, and no seeds give no reading.
    """
    data = Dataset(
        {
            name: (
                ("seed", "rank"),
                array([[0.7, 0.5, nan, 0.6], [0.7, nan, nan, inf]])
            )
            for name in ("neighbor_anisotropy", "uniform_anisotropy")
        },
        coords = {"rank": [1, 2, 3, 4]}
    )

    for sample in anisotropic({10: data})["10"].values():
        assert sample["seeds"] == [2, 1, 0, 1]
        assert sample["mean"] == [0.7, 0.5, None, 0.6]
        assert sample["error"] == [0.0, None, None, None]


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
                    "border_density"  : ("seed", array([1.2, nan, inf])),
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
        "error" : 1.0,
        "mean"  : 5.0,
        "seeds" : 2,
        "size"  : 10
    }
    assert summary["statistics"]["group_speed_m_s"]["flocking"][0]["seeds"] == 3


@mark.parametrize(
    ("kept", "read", "records"),
    [
        param(
            {"coupling": "old", "flown_under": {"coupling": "c", "heading": "h"}},
            {"heading": "new", "flown_under": {"heading": "i"}},
            {"coupling": "c", "heading": "i"},
            id = "a-reflown-trial-takes-its-record"
        ),
        param(
            {"coupling": "old", "flown_under": {"heading": "h"}},
            {"heading": "new"},
            {},
            id = "an-unrecorded-trial-keeps-none"
        ),
        param(
            {"coupling": "old", "flown_under": {"heading": "h"}},
            {"heading": "new", "flown_under": {"noise": "n"}},
            {"noise": "n"},
            id = "an-uncharted-trial-takes-its-record"
        )
    ]
)
def test_a_merge_lays_each_flown_trial_over_the_kept_ones(
    kept    : dict,
    read    : dict,
    records : dict
):
    """
    Asserts that a merge keeps the figures of a trial the run did not fly,
    takes the ones it did, and holds a record only beside the figures it was
    read with.
    """
    assert merged(kept, read) == {"coupling": "old", "heading": "new"} | (
        {"flown_under": records} if records else {}
    )


def test_the_sweep_reads_each_statistic_by_flight_and_size(tmp_path: Path):
    """
    Asserts that the sweep's means and standard errors sit by statistic,
    flight, and size, a mean no seed measured written as `None`, beside each
    size's run, the settings the tree carries, the slopes against the size,
    and the rank correlation of the group speed with the size.
    """
    settings = Sweep(pilot_seeds=3).settings(Plan(settled_s=5.0))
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
        "error" : 0.5,
        "mean"  : 100.5,
        "seeds" : 2,
        "size"  : 100
    }
    assert summary["statistics"]["wave_speed_m_s"][CONTROL][0] == {
        "error" : None,
        "mean"  : None,
        "seeds" : 0,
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
            values[1, 1] = [nan, inf]
        else:
            values[1, 0, 1] = nan
        Dataset(
            {statistic: (("candidate", "condition", "seed"), values)},
            coords = {"condition": conditions, "candidate": [REFERENCE, "other"]}
        ).to_netcdf(tmp_path / f"{name}.nc")

    trials = measured(tmp_path)

    assert {name: set(held) for name, held in trials.items()} == {
        "coupling" : {"other", REFERENCE},
        "heading"  : {"other", REFERENCE},
        "readings" : {"coupling", "heading"}
    }
    assert trials["coupling"]["other"]["sparse"] == {
        "error" : 0.0,
        "mean"  : 0.2
    }
    assert trials["coupling"][REFERENCE]["middle"] == {"error": 0.0, "mean": 0.4}
    assert trials["coupling"]["other"]["middle"] == {"error": None, "mean": None}
    assert trials["heading"][REFERENCE] == {
        "large" : {"error": 0.1, "mean": 0.6},
        "small" : {"error": 0.0, "mean": 0.4}
    }
    assert trials["heading"]["other"]["large"] == {"error": None, "mean": 0.5}
