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

from thermur.docs.measured  import anisotropic, measured, merged, swept
from thermur.metrics.norms  import Norms
from thermur.metrics.sweep  import CONTROL
from thermur.metrics.trials import REFERENCE, SIZES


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
    Asserts that a single spacing supplies no verdict on the spread across
    spacings. The record keeps the readings by rule, condition, seed, and
    rank, with `None` wherever a value is not finite, beside each drift's
    likelihood on each replayed flight.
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
    assert "favored" not in found
    assert found["log_likelihood"] == {
        "coupling": {
            "salient" : {"salient": None, REFERENCE: -3.0},
            REFERENCE : {"salient": -4.0, REFERENCE: -5.0}
        }
    }


@mark.parametrize(
    ("slot", "statistic", "condition"),
    [
        param("coupling", "fragments", "dense", id="coupling-without-polarization"),
        param("heading", "polarization", "small", id="heading-without-turn-reach")
    ]
)
def test_a_charted_trial_without_its_charted_statistic_omits_its_summary(
    tmp_path  : Path,
    slot      : str,
    statistic : str,
    condition : str
):
    """
    Asserts that a coupling or heading table lacking its charted statistic
    omits its top-level chart entry while keeping the readings it carries.
    """
    Dataset(
        {statistic: (("candidate", "condition", "seed"), array([[[1.0, 2.0]]]))},
        coords = {"candidate": [REFERENCE], "condition": [condition]}
    ).to_netcdf(tmp_path / f"{slot}_trial.nc")

    found = measured(tmp_path)

    assert slot not in found
    assert found["readings"] == {
        slot: {statistic: {REFERENCE: {condition: [1.0, 2.0]}}}
    }


@mark.parametrize(
    ("candidates", "offsets", "conditions", "saved", "favored"),
    [
        param(
            [REFERENCE, "marginal"],
            [0.0005, 0.0205, 0.0205, 0.0205],
            list(SIZES),
            [False, True],
            {"speed": []},
            id = "a-saved-pass-within-the-sample-error-fails"
        ),
        param(
            [REFERENCE, "marginal"],
            [0.0, 0.0, 0.0, 0.0],
            list(SIZES),
            [False, False],
            {"speed": ["marginal"]},
            id = "a-saved-fail-past-the-sample-error-passes"
        ),
        param(
            [REFERENCE, "marginal"],
            [0.0, 0.0, 0.0, 0.0],
            list(SIZES),
            None,
            {"speed": ["marginal"]},
            id = "a-table-without-a-saved-verdict"
        ),
        param(
            [REFERENCE, "marginal"],
            [0.0, 0.0, 0.0, 0.0],
            list(SIZES)[:-1],
            [False, True],
            None,
            id = "a-table-missing-a-measured-condition-keeps-no-verdict"
        ),
        param(
            ["other", "marginal"],
            [0.0, 0.0, 0.0, 0.0],
            list(SIZES),
            [False, True],
            None,
            id = "a-table-missing-the-reference-keeps-no-verdict"
        )
    ]
)
def test_a_record_scores_its_verdict_from_the_readings(
    tmp_path   : Path,
    candidates : list[str],
    offsets    : list[float],
    conditions : list[str],
    saved      : list[bool] | None,
    favored    : dict | None
):
    """
    Asserts that the record scores the readings afresh. A gain of 0.0045
    exceeds the population error of 0.0043 but falls within the sample error
    of 0.005. A missing reference or condition leaves the trial without
    a verdict.
    """
    table = Dataset(
        {
            "polarization": (
                ("candidate", "condition", "seed"),
                Norms.shipped()["polarization"].figure + array(
                    [
                        [[0.02] * 4] * len(conditions),
                        [offsets] * len(conditions)
                    ]
                )
            )
        },
        coords = {"candidate": candidates, "condition": conditions}
    )
    if saved is not None:
        table["favored"] = ("candidate", array(saved))
    table.to_netcdf(tmp_path / "speed_trial.nc")

    assert measured(tmp_path).get("favored") == favored


def test_a_record_scores_only_the_conditions_in_the_trial(tmp_path: Path):
    """
    Asserts that salience wins at the three trial spacings even when an
    extra spacing would put its polarization farther from the norm.
    """
    norm = Norms.shipped()["polarization"].figure
    dims = ("candidate", "condition", "seed")
    Dataset(
        {
            "alignment_by_rank" : (dims, array([[[0.5] * 2] * 4] * 2)),
            "polarization"      : (
                dims,
                array([[[norm - 0.01] * 2] * 4, [[norm] * 2] * 3 + [[0.0] * 2]])
            )
        },
        coords = {
            "candidate" : [REFERENCE, "salient"],
            "condition" : ["dense", "middle", "sparse", "extra"]
        }
    ).to_netcdf(tmp_path / "coupling_trial.nc")

    assert measured(tmp_path)["favored"] == {"coupling": ["salient"]}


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


def test_the_sweep_omits_a_single_seed_standard_error(tmp_path: Path):
    """
    Asserts that `swept` leaves the standard error unset when fewer than two
    finite seeds contributed.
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
                    "rearrangement_s"   : 3.0
                } if path == str(size) else {}
            )
            for size in (10, 100)
            for path in (str(size), f"{size}/{CONTROL}")
        }
    ).to_netcdf(tmp_path / "sweep.nc")

    summary = swept(tmp_path)

    assert summary["statistics"]["border_density"]["flocking"][0] == {
        "error" : None,
        "mean"  : 1.2,
        "size"  : 10
    }
    assert summary["statistics"]["wave_speed_m_s"]["flocking"][0] == {
        "error" : 1.0,
        "mean"  : 5.0,
        "size"  : 10
    }


@mark.parametrize(
    ("replaced", "untouched"),
    [
        param("coupling", "heading", id="coupling-omits-its-chart-summary"),
        param("heading", "coupling", id="heading-omits-its-chart-summary")
    ]
)
def test_a_merge_drops_the_previous_chart_entry_of_a_replaced_trial(
    replaced  : str,
    untouched : str
):
    """
    Asserts that a replaced coupling or heading trial omitting its charted
    statistic drops its previous chart entry and omitted record sections
    while leaving the untouched trial in place.
    """
    kept = {
        "coupling"    : {"old": "c"},
        "favored"     : {"coupling": ["a"], "heading": ["b"]},
        "flown_under" : {"coupling": "c0", "heading": "h0"},
        "heading"     : {"old": "h"},
        "readings"    : {"coupling": {"old": 1}, "heading": {"old": 2}}
    }
    read = {
        "flown_under" : {replaced: "new_under"},
        "readings"    : {replaced: {"new": 3}}
    }

    assert merged(kept, read) == {
        untouched     : kept[untouched],
        "favored"     : {untouched: kept["favored"][untouched]},
        "flown_under" : {
            replaced  : "new_under",
            untouched : kept["flown_under"][untouched]
        },
        "readings"    : {
            untouched : kept["readings"][untouched],
            replaced  : {"new": 3}
        }
    }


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
        "error" : 0.5,
        "mean"  : 100.5,
        "size"  : 100
    }
    assert summary["statistics"]["wave_speed_m_s"][CONTROL][0] == {
        "error" : None,
        "mean"  : None,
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
    Asserts that a condition without a finite reading drops out of both
    the chart and the record. Each remaining condition carries the mean and
    standard error across finite seeds for each rule.
    """
    for name, statistic, conditions in (
        ("coupling_trial", "polarization", ["dense", "middle", "sparse"]),
        ("heading_trial", "turn_reach", ["large", "small", "spontaneous"])
    ):
        values = array([[[0.5, 0.7], [0.4, 0.4], [nan, nan]]] * 2)
        if name == "coupling_trial":
            values[:, 2] = 0.2
            values[1, 1] = [nan, inf]
        else:
            values[1, 0, 1] = nan
            values[1, 2]    = [inf, -inf]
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
    assert set(trials["readings"]["heading"]["turn_reach"][REFERENCE]) == {
        "large", "small"
    }
    assert trials["heading"]["other"]["large"] == {"error": None, "mean": 0.5}
