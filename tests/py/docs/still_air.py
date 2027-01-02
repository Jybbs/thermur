"""
Pins `StillAir` and its helpers, covering every table and result paragraph
`mise render` writes onto The Flock in Still Air from `still-air.json`.
"""

from collections.abc import Sequence
from pathlib         import Path
from pydantic        import ValidationError
from pytest          import mark, param, raises

from thermur.docs.measured  import STILL_AIR
from thermur.docs.still_air import (
    RankSample,
    SpeedTrend,
    StillAir,
    SweepPoint,
    SweepRun,
    SweepSettings,
    SweepSlope,
    border_verdict,
    oxford,
    rank_reading,
    ratio_text,
    rounded_span,
    shift_verb
)
from thermur.metrics.norms import Norm, Norms
from thermur.metrics.sweep import CONTROL


def ranked(
    seeds   : Sequence[int],
    uniform : Sequence[int] | None = None
) -> dict[str, dict[str, list]]:
    """
    Builds one size's anisotropy as `still-air.json` writes it, the flock's
    ranks counting `seeds` and the uniform null's counting `uniform`, or
    `seeds` where a case passes none, each rank reading a mean of 0.5 beside
    an error of 0.01.
    """
    return {
        kind: {
            "error" : [0.01] * len(counts),
            "mean"  : [0.5] * len(counts),
            "seeds" : list(counts)
        }
        for kind, counts in (("neighbor", seeds), ("uniform", uniform or seeds))
    }


def readings(
    means  : Sequence[float | None],
    sizes  : Sequence[int],
    *,
    errors : Sequence[float | None] | None = None,
    seeds  : Sequence[int | None] | None   = None
) -> tuple[SweepPoint, ...]:
    """
    Builds one flight's points for a statistic, one for each of `sizes`
    beside the mean, the standard error, and the seed count at its place,
    leaving unset each list a case passes none of.
    """
    blank = [None] * len(sizes)
    return tuple(
        SweepPoint(
            error = error,
            mean  = mean,
            seeds = count,
            size  = size
        )
        for count, error, mean, size in zip(
            seeds or blank,
            errors or blank,
            means,
            sizes,
            strict = True
        )
    )


@mark.parametrize(
    ("count", "refusal"),
    [
        param(
            11,
            "`polarization` counts 11 seeds under `flocking` at 10 drones, where "
            "the run launched 10",
            id = "above-the-launch"
        ),
        param(-1, "greater than or equal to 0", id="negative")
    ]
)
def test_a_mean_counting_seeds_its_run_never_launched_is_refused(
    count   : int,
    refusal : str
):
    """
    Asserts that a mean counting more seeds than the run at its size
    launched fails validation naming the statistic, the flight, and the
    size, as does a count below zero, so neither reads as every seed.
    """
    with raises(ValidationError, match=refusal):
        sample_sweep(
            sizes      = (10,),
            statistics = {
                "polarization": {"flocking": readings([0.8], [10], seeds=[count])}
            }
        )


def sample_sweep(
    *,
    runs       : dict[str, SweepRun] | None   = None,
    settings   : SweepSettings | None         = None,
    sizes      : tuple[int, ...]              = (10, 30, 100, 300),
    slopes     : dict[str, SweepSlope] | None = None,
    speed_corr : SpeedTrend | None            = SpeedTrend(
        p   = 0.001,
        rho = -0.92
    ),
    statistics : dict[str, dict[str, tuple[SweepPoint, ...]]] | None = None
) -> StillAir:
    """
    Builds a `StillAir` record with shipped norms and sensible defaults that
    individual tests override.
    """
    default_runs = {
        str(size): SweepRun(
            autocorrelation_s = 10.0,
            duration_s        = 620.0,
            rearrangement_s   = 120.0,
            seeds             = 10
        )
        for size in sizes
    }
    return StillAir(
        norms         = Norms.shipped().root,
        runs          = default_runs if runs is None else runs,
        settings      = settings,
        sizes         = sizes,
        slopes        = {} if slopes is None else slopes,
        speed_by_size = speed_corr,
        statistics    = {} if statistics is None else statistics
    )


@mark.parametrize(
    ("changed", "refusal"),
    [
        param(
            {
                "settings" :
                    SweepSettings.from_defaults().model_dump() | {"pilot_seeds": 2},
                "runs"     : {"10": {"autocorrelation_seeds": 3, "duration_s": 620.0}}
            },
            "The pilot's autocorrelation at 10 drones counts 3 seeds but launched 2",
            id = "pilot-above-the-launch"
        ),
        param(
            {"anisotropy": {"flocking": {"10": ranked([11, 10])}}},
            "The flock's anisotropy counts 11 seeds under `flocking` at 10 drones, "
            "where the run launched 10",
            id = "rank-above-the-launch"
        ),
        param(
            {"anisotropy": {"flocking": {"10": {"neighbor": {}}}}},
            "uniform\n  Field required",
            id = "no-uniform-null"
        ),
        param(
            {
                "anisotropy": {
                    "flocking": {
                        "10": {
                            "neighbor" : {
                                "error" : [0.01],
                                "mean"  : [0.5, 0.4],
                                "seeds" : [10, 10]
                            },
                            "uniform"  : {"error": [], "mean": [], "seeds": []}
                        }
                    }
                }
            },
            "A sample's means, standard errors, and seed counts number 2, 1, and 2",
            id = "ragged-ranks"
        ),
        param(
            {
                "anisotropy": {
                    "flocking" : {"10": ranked([10, 10])},
                    CONTROL    : {"10": ranked([10, 10, 10])}
                }
            },
            "The anisotropy samples read 2 and 3 ranks",
            id = "uneven-ranks"
        ),
        param(
            {"anisotropy": {"flocking": {"20": ranked([10])}}},
            "The anisotropy under `flocking` names a size of `20` the sweep did not "
            "fly",
            id = "unflown-size"
        ),
        param(
            {
                "norms": Norms.shipped().model_dump(mode="json")
                | {
                    "polarization": {
                        "doi"    : "10.1/a",
                        "figure" : 0.0,
                        "system" : "starlings",
                        "unit"   : ""
                    }
                }
            },
            "The norm of `polarization` sets a figure of zero, which the page "
            "divides its statistic by",
            id = "zero-divisor"
        ),
        param(
            {
                "norms"      : Norms.shipped().model_dump(mode="json")
                | {
                    "middle_aspect_ratio": {
                        "above"  : True,
                        "doi"    : "10.1/a",
                        "figure" : 0.0,
                        "system" : "starlings",
                        "unit"   : ""
                    }
                },
                "statistics" : {
                    "middle_aspect_ratio": {
                        "flocking": [{"mean": 2.0, "seeds": 10, "size": 10}]
                    }
                }
            },
            "The norm of `middle_aspect_ratio` sets a figure of zero, which the "
            "page divides its statistic by",
            id = "zero-lower-bound"
        ),
        param(
            {
                "norms": Norms.shipped().model_dump(mode="json")
                | {
                    "polarization": {
                        "doi"    : "10.1/a",
                        "figure" : float("nan"),
                        "system" : "starlings",
                        "unit"   : ""
                    }
                }
            },
            "norms.polarization.figure\n  Input should be a finite number",
            id = "undefined-norm"
        )
    ]
)
def test_a_sweep_no_region_can_render_is_refused(changed: dict, refusal: str):
    """
    Asserts that an anisotropy counting more seeds at a rank than its run
    launched, one missing the uniform null, one whose ranks differ in length
    within a sample or across samples, one at a size the sweep did not fly,
    a norm of zero the page divides by, a lower bound's included, and a norm
    JSON has no literal for each fail validation naming what they break, so
    `Document` reports them on the measured file before any region renders.
    """
    sweep = sample_sweep(
        sizes      = (10,),
        statistics = {"polarization": {"flocking": readings([0.8], [10], seeds=[10])}}
    )

    with raises(ValidationError, match=refusal):
        StillAir.model_validate(sweep.model_dump(mode="json") | changed)


@mark.parametrize(
    ("anisotropy", "sizes", "statistics", "shortfall"),
    [
        param(
            {
                "flocking" : {"10": ranked([9, 10], uniform=[10, 10])},
                CONTROL    : {"10": ranked([10, 10])}
            },
            (10,),
            {
                "polarization": {
                    "flocking" : readings([0.8], [10], seeds=[10]),
                    CONTROL    : readings([0.8], [10], seeds=[10])
                }
            },
            "at every size except the flock's anisotropy at 10 drones (as few as 9).",
            id = "rank-short-of-the-launch"
        ),
        param(
            {},
            (10, 30),
            {
                "polarization": {
                    "flocking" : readings([0.8], [10], seeds=[10]),
                    CONTROL    : readings([0.8, 0.7], [10, 30], seeds=[10, 10])
                }
            },
            "at every size except polarization at 30 drones (unrecorded).",
            id = "largest-point-left-out"
        ),
        param(
            {
                "flocking" : {"10": ranked([10])},
                CONTROL    : {"10": ranked([10]), "30": ranked([10])}
            },
            (10, 30),
            {
                "polarization": {
                    "flocking" : readings([0.8, 0.7], [10, 30], seeds=[10, 10]),
                    CONTROL    : readings([0.8, 0.7], [10, 30], seeds=[10, 10])
                }
            },
            "at every size except the anisotropy at 30 drones (unrecorded).",
            id = "largest-anisotropy-left-out"
        ),
        param(
            {
                "flocking" : {
                    "10": {
                        kind: {"error": [None], "mean": [None], "seeds": [10]}
                        for kind in ("neighbor", "uniform")
                    }
                },
                CONTROL    : {"10": ranked([10])}
            },
            (10,),
            {
                "polarization": {
                    "flocking" : readings([0.8], [10], seeds=[10]),
                    CONTROL    : readings([0.8], [10], seeds=[10])
                }
            },
            "at every size except the flock's anisotropy at 10 drones (a rank "
            "unread) and the uniform null's anisotropy at 10 drones (a rank "
            "unread).",
            id = "rank-unread-counting-every-seed"
        ),
        param(
            {},
            (10,),
            {
                "polarization": {
                    "flocking" : readings([None], [10], seeds=[10]),
                    CONTROL    : readings([0.8], [10], seeds=[10])
                }
            },
            "at every size except polarization at 10 drones (unread).",
            id = "mean-unread-counting-every-seed"
        ),
        param(
            {},
            (10,),
            {"polarization": {"flocking": readings([0.8], [10], seeds=[10])}},
            "for every flocking statistic, and in the control except "
            "polarization at 10 drones (unrecorded).",
            id = "control-series-left-out"
        )
    ]
)
def test_a_seed_average_is_claimed_only_where_every_mean_counts_every_seed(
    anisotropy : dict[str, dict[str, dict[str, dict[str, list]]]],
    shortfall  : str,
    sizes      : tuple[int, ...],
    statistics : dict[str, dict[str, tuple[SweepPoint, ...]]]
):
    """
    Asserts that a rank of the anisotropy counting fewer seeds than its run
    launched or reading no mean, an anisotropy leaving out a size the sweep
    flew, a statistic whose series leaves out a size, a mean left unread
    beside a full seed count, and a flight with no series at all each read
    as short of every seed rather than as averaging all of them.
    """
    summary = StillAir(
        anisotropy = anisotropy,
        norms      = Norms.shipped().root,
        runs = {str(size): SweepRun(duration_s=620.0, seeds=10) for size in sizes},
        sizes      = sizes,
        statistics = statistics
    ).seed_summary

    assert "averages all 10 seeds" not in summary
    assert summary.endswith(shortfall)


def test_a_mean_counting_every_seed_its_run_launched_is_kept():
    """
    Asserts that a mean counting exactly the seeds its run launched
    validates and reads as all of them.
    """
    sweep = sample_sweep(
        sizes      = (10,),
        statistics = {
            "polarization": {
                "flocking" : readings([0.8], [10], seeds=[10]),
                CONTROL    : readings([0.8], [10], seeds=[10])
            }
        }
    )

    assert "averages all 10 seeds for every statistic" in sweep.seed_summary


@mark.parametrize(
    ("text", "refusal"),
    [
        param(
            '{"speed_by_size": {"p": NaN, "rho": 0.1}}',
            "finite number",
            id = "undefined-figure"
        ),
        param('{"sizes": [10', "Expecting", id="unparsed"),
        param(
            '{"sizes": [10], "sizes": [30]}',
            "names `sizes` more than once",
            id = "repeated-key"
        )
    ]
)
def test_an_invalid_sweep_file_is_refused_under_its_path(
    refusal  : str,
    text     : str,
    tmp_path : Path
):
    """
    Asserts that a sweep file holding a figure JSON has no literal for, one
    that fails to parse, and one naming a key twice each raise a validation
    error titled with the file's path from the root, which `repo:audit`
    reports as a finding on that file.
    """
    (tmp_path / STILL_AIR).parent.mkdir(parents=True)
    (tmp_path / STILL_AIR).write_text(text, encoding="utf-8")

    with raises(ValidationError, match=refusal) as refused:
        StillAir.read(tmp_path)

    assert refused.value.title == str(STILL_AIR)


def test_a_rank_correlation_of_zero_does_not_read_as_a_constant_speed():
    """
    Asserts that group speeds ranging twofold across sizes with no rank
    trend are reported without calling the speed constant or confined.
    """
    sizes   = (10, 30, 100, 300, 1000, 3000)
    ranging = sample_sweep(
        sizes      = sizes,
        speed_corr = SpeedTrend(p=1.0, rho=0.0),
        statistics = {
            "group_speed_m_s": {
                "flocking": readings(
                    means = [9.0, 6.0, 12.0, 12.0, 6.0, 9.0],
                    seeds = [10] * 6,
                    sizes = sizes
                )
            }
        }
    ).group_speed

    assert "constant" not in ranging
    assert ranging.endswith(
        "The sweep cannot tell that correlation from the starlings', and a rank "
        "correlation reads the order of the speeds across sizes rather than their "
        "range, so it does not show the speed confined."
    )


def test_a_rank_trend_in_the_group_speed_claims_no_range_of_speeds():
    """
    Asserts that a perfect rank correlation across six means spanning only
    0.0005 m/s reads as a speed falling in rank with size, never as one left
    unconfined, since rank order alone establishes no range.
    """
    sizes = (10, 30, 100, 300, 1000, 3000)
    text  = sample_sweep(
        sizes      = sizes,
        speed_corr = SpeedTrend(p=0.0, rho=-1.0),
        statistics = {
            "group_speed_m_s": {
                "flocking": readings(
                    means = [9.9905, 9.9904, 9.9903, 9.9902, 9.9901, 9.9900],
                    seeds = [10] * 6,
                    sizes = sizes
                )
            }
        }
    ).group_speed

    assert "confined" not in text
    assert text.endswith(
        "Its speed falls in rank with its size where a starling flock's does not, "
        "though a rank correlation reads the order of the speeds rather than their "
        "range, so it does not show how far the speed strays, and the sweep does "
        "not measure why."
    )


def test_alignment_covers_norm_positions_and_control_gaps():
    """
    Asserts that `alignment` handles every relation to the starling norm,
    single-size sweeps, and sweeps with or without a control.
    """
    below = sample_sweep(
        sizes      = (10, 300),
        statistics = {
            "polarization": {
                "flocking" : (
                    SweepPoint(error=0.02, mean=0.86, size=10),
                    SweepPoint(error=0.01, mean=0.73, size=300)
                ),
                CONTROL    : (
                    SweepPoint(error=0.02, mean=0.87, size=10),
                    SweepPoint(error=0.01, mean=0.66, size=300)
                )
            }
        }
    ).alignment
    assert "0.86 at 10 drones and falls to 0.73 at 300" in below
    assert "below the starlings' $`0.96 \\pm 0.03`$ at every size" in below
    assert "control falls to 0.66" in below
    assert "at most 0.07" in below

    above = sample_sweep(
        sizes      = (10,),
        statistics = {
            "polarization": {
                "flocking" : (SweepPoint(error=0.01, mean=0.995, size=10),),
                CONTROL    : (SweepPoint(error=0.01, mean=0.95, size=10),)
            }
        }
    ).alignment
    assert "above the starlings'" in above
    assert "control reads 0.95" in above

    within = sample_sweep(
        sizes      = (10, 100),
        statistics = {
            "polarization": {
                "flocking": (
                    SweepPoint(error=0.01, mean=0.95, size=10),
                    SweepPoint(error=0.01, mean=0.97, size=100)
                )
            }
        }
    ).alignment
    assert "rises to 0.97 at 100" in within
    assert "within the starlings'" in within
    assert "control" not in within

    mixed = sample_sweep(
        sizes      = (10, 100),
        statistics = {
            "polarization": {
                "flocking": (
                    SweepPoint(error=0.01, mean=0.85, size=10),
                    SweepPoint(error=0.01, mean=0.95, size=100)
                )
            }
        }
    ).alignment
    assert "within the starlings' $`0.96 \\pm 0.03`$ at 100 drones" in mixed

    straddling = StillAir(
        norms = {
            "polarization": Norm(
                doi    = "10.1/a",
                figure = 0.96,
                system = "starlings",
                unit   = ""
            )
        },
        sizes      = (10, 100),
        statistics = {
            "polarization": {
                "flocking": (
                    SweepPoint(mean=0.90, size=10),
                    SweepPoint(mean=0.99, size=100)
                )
            }
        }
    ).alignment
    assert "straddling the starlings' $`0.96`$ across sizes" in straddling

    holding = sample_sweep(
        sizes      = (10, 300),
        statistics = {
            "polarization": {
                "flocking" : (
                    SweepPoint(error=0.01, mean=0.86, size=10),
                    SweepPoint(error=0.01, mean=0.86, size=300)
                ),
                CONTROL    : (
                    SweepPoint(error=0.01, mean=0.92, size=10),
                    SweepPoint(error=0.01, mean=0.92, size=300)
                )
            }
        }
    ).alignment
    assert "holds a polarization of 0.86 from 10 to 300 drones" in holding
    assert "The control holds at 0.92" in holding
    assert "by at most 0.06." in holding

    low, high = Norms.shipped().root["polarization"].bounds
    at_low    = sample_sweep(
        sizes      = (10,),
        statistics = {"polarization": {"flocking": (SweepPoint(mean=low, size=10),)}}
    ).alignment
    assert "within the starlings' $`0.96 \\pm 0.03`$ at every size" in at_low

    at_high = sample_sweep(
        sizes      = (10,),
        statistics = {"polarization": {"flocking": (SweepPoint(mean=high, size=10),)}}
    ).alignment
    assert "within the starlings' $`0.96 \\pm 0.03`$ at every size" in at_high


def test_anisotropy_names_the_sizes_without_an_excess_as_a_list():
    """
    Asserts that the sizes whose nearest rank shows no excess above one
    third read as one list joined by `and`.
    """
    flat = RankSample(
        above = False,
        error = (0.01,),
        mean  = (0.3,),
        seeds = (10,)
    )
    sweep = StillAir(
        anisotropy = {
            "flocking": {
                size: {"neighbor": flat, "uniform": flat}
                for size in ("10", "30")
            }
        },
        sizes = (10, 30)
    )
    assert "At 10 and 30 drones, the flock shows no excess" in sweep.anisotropy_section


@mark.parametrize(
    ("errors", "verdict"),
    [
        param((0.0,), "with a standard error of zero", id="zero"),
        param((0.0, 0.1), "by at least 5 standard errors", id="mixed"),
        param((None,), "two standard errors do not support that", id="missing"),
        param((0.0, None), "do not support that at every size", id="one missing")
    ]
)
def test_border_verdicts_count_a_zero_standard_error_as_support(
    errors  : tuple[float | None, ...],
    verdict : str
):
    """
    Pins that a border mean whose standard error is zero clears two standard
    errors, while a mean with no standard error recorded does not.
    """
    readings = [
        SweepPoint(error=error, mean=0.5, size=10 * place)
        for place, error in enumerate(errors, start=1)
    ]
    assert verdict in border_verdict(readings)


def test_connectivity_covers_single_and_multiple_sizes_and_control():
    """
    Asserts that `connectivity` summarizes single-size and multi-size sweeps
    beside a control that either exceeds or falls at or below the flock.
    """
    single = sample_sweep(
        sizes      = (10,),
        statistics = {"connected": {"flocking": (SweepPoint(mean=0.77, size=10),)}}
    ).connectivity
    assert single == "The largest radio group holds 0.77 of the flock at 10 drones."

    higher_control = sample_sweep(
        sizes      = (300, 1000, 3000),
        statistics = {
            "connected": {
                "flocking" : (
                    SweepPoint(mean=0.41, size=300),
                    SweepPoint(mean=0.78, size=1000),
                    SweepPoint(mean=0.76, size=3000)
                ),
                CONTROL    : (
                    SweepPoint(mean=0.57, size=300),
                    SweepPoint(mean=0.95, size=1000),
                    SweepPoint(mean=0.98, size=3000)
                )
            }
        }
    ).connectivity
    assert "0.41 to 0.78 of the flock across sizes" in higher_control
    assert "least at 300 drones and most at 1,000" in higher_control
    assert "0.95 and 0.98 at 1,000 and 3,000 drones" in higher_control
    assert "spreads a large flock" in higher_control

    lower_control = sample_sweep(
        sizes      = (100, 300),
        statistics = {
            "connected": {
                "flocking" : (
                    SweepPoint(mean=0.80, size=100),
                    SweepPoint(mean=0.85, size=300)
                ),
                CONTROL    : (
                    SweepPoint(mean=0.70, size=100),
                    SweepPoint(mean=0.75, size=300)
                )
            }
        }
    ).connectivity
    assert "The control's holds 0.70 and 0.75 at 100 and 300 drones." in lower_control
    assert "spreads a large flock" not in lower_control

    flat = sample_sweep(
        sizes      = (10, 30),
        statistics = {
            "connected": {
                "flocking": (
                    SweepPoint(mean=1.0, size=10),
                    SweepPoint(mean=1.0, size=30)
                )
            }
        }
    ).connectivity
    assert flat == "The largest radio group holds 1.00 of the flock at every size."

    equal_control = sample_sweep(
        sizes      = (100, 300),
        statistics = {
            "connected": {
                "flocking" : (
                    SweepPoint(mean=0.80, size=100),
                    SweepPoint(mean=0.85, size=300)
                ),
                CONTROL    : (
                    SweepPoint(mean=0.80, size=100),
                    SweepPoint(mean=0.85, size=300)
                )
            }
        }
    ).connectivity
    assert "The control's holds 0.80 and 0.85 at 100 and 300 drones." in equal_control
    assert "spreads" not in equal_control


@mark.parametrize(
    ("sweep", "reading"),
    [
        param(
            sample_sweep(
                sizes      = (10, 100, 300),
                statistics = {
                    "polarization"            : {
                        "flocking": readings([0.86, 0.75, 0.73], [10, 100, 300])
                    },
                    "speed_correlation_ratio" : {
                        "flocking" : readings([0.26, 0.13, 0.15], [10, 100, 300]),
                        CONTROL    : readings([0.06, 0.04, 0.11], [10, 100, 300])
                    }
                }
            ),
            "The length over which speeds correlate holds 0.13 to 0.15 of the "
            "extent from 100 drones up, under half the starlings' $`0.36`$, and "
            "the control's own share reads 0.04 below the flock's at the largest "
            "size. The group speed falls with size, at a rank correlation of "
            "$`-0.92`$, where a starling flock's holds. So the sweep does not show "
            "the flock near a critical point, and the polarization below the "
            "starlings' at every size points to a flock less ordered than a "
            "starling flock.",
            id = "short-and-falling"
        ),
        param(
            sample_sweep(
                sizes      = (10, 30),
                speed_corr = SpeedTrend(p=0.01, rho=0.8),
                statistics = {
                    "polarization"            : {
                        "flocking": readings([0.95, 0.97], [10, 30])
                    },
                    "speed_correlation_ratio" : {
                        "flocking" : readings([0.30, 0.20], [10, 30]),
                        CONTROL    : readings([0.35, None], [10, 30])
                    }
                }
            ),
            "The length over which speeds correlate holds 0.20 to 0.30 of the "
            "extent across sizes, below the starlings' $`0.36`$, and the control's "
            "own share reads 0.05 above the flock's at 10 drones, the largest size "
            "both flights measured. The group speed rises with size, at a rank "
            "correlation of $`0.80`$, where a starling flock's holds. So the sweep "
            "does not show the flock near a critical point.",
            id = "control-missing-at-the-largest-size"
        ),
        param(
            sample_sweep(
                sizes      = (100, 300),
                speed_corr = SpeedTrend(p=0.4, rho=-0.1),
                statistics = {
                    "extent_m"                : {
                        "flocking": readings([100.0, 200.0], [100, 300])
                    },
                    "speed_correlation_m"     : {
                        "flocking": readings([40.0, 90.0], [100, 300])
                    },
                    "speed_correlation_ratio" : {
                        "flocking" : readings([0.40, 0.45], [100, 300]),
                        CONTROL    : readings([0.40, 0.451], [100, 300])
                    }
                }
            ),
            "The length over which speeds correlate holds 0.40 to 0.45 of the "
            "extent across sizes, against the starlings' $`0.36`$, and the "
            "control's own share matches the flock's at the largest size. The "
            "group speed shows a rank correlation with size of $`-0.10`$, which "
            "the sweep cannot tell from the starlings'. So the sweep reads the "
            "first sign as the starling studies do but cannot show the second, "
            "since a rank correlation reads the order of the speeds across sizes "
            "rather than their range, so it cannot show the speed held in a "
            "narrow band, and neither is a response to a push, the direct test of "
            "a critical point.",
            id = "first-sign-alone"
        ),
        param(
            sample_sweep(
                sizes      = (100, 300, 1000),
                speed_corr = SpeedTrend(p=0.4, rho=-0.1),
                statistics = {
                    "extent_m"                : {
                        "flocking": readings([100.0, 200.0, 400.0], [100, 300, 1000])
                    },
                    "speed_correlation_m"     : {
                        "flocking": readings([40.0, 20.0, 8.0], [100, 300, 1000])
                    },
                    "speed_correlation_ratio" : {
                        "flocking": readings([0.40, 0.10, 0.02], [100, 300, 1000])
                    }
                }
            ),
            "The length over which speeds correlate holds 0.02 to 0.40 of the "
            "extent across sizes, against the starlings' $`0.36`$. The group "
            "speed shows a rank correlation with size of $`-0.10`$, which the "
            "sweep cannot tell from the starlings'. So the sweep does not show the "
            "flock near a critical point, since the length itself, 40 m at 100 "
            "drones, 20 m at 300, and 8 m at 1,000, does not grow with the flock "
            "at every step.",
            id = "share-reaching-the-norm-as-the-length-shrinks"
        ),
        param(
            sample_sweep(
                sizes      = (100, 300),
                speed_corr = SpeedTrend(p=0.4, rho=-0.1),
                statistics = {
                    "extent_m"                : {
                        "flocking": readings([100.0, None], [100, 300])
                    },
                    "speed_correlation_ratio" : {
                        "flocking": readings([0.40, 0.45], [100, 300])
                    }
                }
            ),
            "The length over which speeds correlate holds 0.40 to 0.45 of the "
            "extent across sizes, against the starlings' $`0.36`$. The group "
            "speed shows a rank correlation with size of $`-0.10`$, which the "
            "sweep cannot tell from the starlings'. So the sweep contradicts "
            "neither sign but measured too little to show either, since without "
            "the length in meters at all those sizes it cannot show the length "
            "growing with the flock, and a rank correlation reads the order of "
            "the speeds across sizes rather than their range, so it cannot show "
            "the speed held in a narrow band.",
            id = "extent-unread"
        ),
        param(
            sample_sweep(
                sizes      = (10, 30, 100, 300, 1000, 3000),
                speed_corr = SpeedTrend(p=1.0, rho=0.0),
                statistics = {
                    "group_speed_m_s"         : {
                        "flocking": readings(
                            means = [9.0, 6.0, 12.0, 12.0, 6.0, 9.0],
                            sizes = (10, 30, 100, 300, 1000, 3000)
                        )
                    },
                    "speed_correlation_ratio" : {
                        "flocking": readings(
                            means = [None, None, 0.40, None, None, None],
                            sizes = (10, 30, 100, 300, 1000, 3000)
                        )
                    }
                }
            ),
            "The length over which speeds correlate holds 0.40 of the extent at "
            "100 drones, against the starlings' $`0.36`$. The group speed shows "
            "a rank correlation with size of $`0.00`$, which the sweep cannot tell "
            "from the starlings'. So the sweep contradicts neither sign but "
            "measured too little to show either, since a length read at one size "
            "cannot show it growing with the flock, and a rank correlation reads "
            "the order of the speeds across sizes rather than their range, so it "
            "cannot show the speed held in a narrow band.",
            id = "one-correlation-and-ranging-speeds"
        ),
        param(
            sample_sweep(
                sizes      = (100,),
                speed_corr = SpeedTrend(p=0.4, rho=-0.1),
                statistics = {
                    "speed_correlation_ratio": {"flocking": readings([0.2], [100])}
                }
            ),
            "The length over which speeds correlate holds 0.20 of the extent at "
            "100 drones, below the starlings' $`0.36`$. The group speed shows a "
            "rank correlation with size of $`-0.10`$, which the sweep cannot tell "
            "from the starlings'. So the sweep does not show the flock near a "
            "critical point.",
            id = "no-control"
        ),
        param(
            sample_sweep(sizes=(10,), speed_corr=None),
            "This sweep recorded too little to weigh the flock against a critical "
            "point.",
            id = "too-little"
        )
    ]
)
def test_the_reading_against_a_critical_point_follows_the_measured_sweep(
    reading : str,
    sweep   : StillAir
):
    """
    Asserts that `criticality` states the correlation share, its gap over
    the control at the largest size both flights measured, the direction
    of the group speed, and the polarization only as the sweep measured
    each, and reads the first sign only where the length in meters rises
    from each size to the next, so no figure of the conclusion outlives the
    measurement it quotes.
    """
    assert sweep.criticality == reading


def test_correlation_covers_size_splits_norms_slopes_and_control_gaps():
    """
    Asserts that `correlation` splits small and large sizes when present,
    compares against the starling norm, includes a slope when fitted, and
    reports positive, zero, and negative gaps against the control.
    """
    split = sample_sweep(
        sizes  = (10, 30, 100, 300),
        slopes = {"speed_correlation_ratio": SweepSlope(error=0.023, slope=-0.0664)},
        statistics = {
            "speed_correlation_ratio": {
                "flocking" : (
                    SweepPoint(mean=0.26, size=10),
                    SweepPoint(mean=0.18, size=30),
                    SweepPoint(mean=0.13, size=100),
                    SweepPoint(mean=0.15, size=300)
                ),
                CONTROL    : (
                    SweepPoint(mean=0.06, size=10),
                    SweepPoint(mean=0.03, size=30),
                    SweepPoint(mean=0.04, size=100),
                    SweepPoint(mean=0.11, size=300)
                )
            }
        }
    ).correlation
    assert (
        "0.26 at 10 drones, 0.18 at 30, and 0.13 to 0.15 of the extent from 100"
        in split
    )
    assert "below the starlings' $`0.36`$ at every size" in split
    assert "$`-0.07 \\pm 0.02`$" in split
    assert "0.03 to 0.06 up to 100 drones and 0.11 at 300" in split
    assert "0.04 above the control" in split

    above_and_matched = sample_sweep(
        sizes      = (100,),
        statistics = {
            "speed_correlation_ratio": {
                "flocking" : (SweepPoint(mean=0.45, size=100),),
                CONTROL    : (SweepPoint(mean=0.451, size=100),)
            }
        }
    ).correlation
    assert (
        "0.45 of the extent at 100 drones, above the starlings' $`0.36`$."
        in above_and_matched
    )
    assert "reads 0.45 at 100 drones, matching the flock's share" in above_and_matched

    straddling_and_below = sample_sweep(
        sizes      = (10, 30),
        statistics = {
            "speed_correlation_ratio": {
                "flocking" : (
                    SweepPoint(mean=0.30, size=10),
                    SweepPoint(mean=0.40, size=30)
                ),
                CONTROL    : (
                    SweepPoint(mean=0.35, size=10),
                    SweepPoint(mean=0.45, size=30)
                )
            }
        }
    ).correlation
    assert "against the starlings' $`0.36`$" in straddling_and_below
    assert "reads 0.35 at 10 drones and 0.45 at 30" in straddling_and_below
    assert "up to" not in straddling_and_below
    assert "0.05 below the control" in straddling_and_below

    one_small = sample_sweep(
        sizes      = (10, 100, 300),
        statistics = {
            "speed_correlation_ratio": {
                "flocking": (
                    SweepPoint(mean=0.26, size=10),
                    SweepPoint(mean=0.13, size=100),
                    SweepPoint(mean=0.15, size=300)
                )
            }
        }
    ).correlation
    assert (
        "0.26 at 10 drones and 0.13 to 0.15 of the extent from 100 drones up"
        in one_small
    )

    no_control = sample_sweep(
        sizes      = (100, 300),
        statistics = {
            "speed_correlation_ratio": {
                "flocking": (
                    SweepPoint(mean=0.12, size=100),
                    SweepPoint(mean=0.14, size=300)
                )
            }
        }
    ).correlation
    assert "control" not in no_control

    at_norm = sample_sweep(
        sizes      = (100,),
        statistics = {
            "speed_correlation_ratio": {"flocking": (SweepPoint(mean=0.36, size=100),)}
        }
    ).correlation
    assert "against the starlings' $`0.36`$" in at_norm


def test_correlation_growth_requires_lengths_measured_before_averaging():
    """
    At 100 drones, ratios of 0.1 and 0.7 over 100 and 300 m give lengths
    of 10 and 210 m. Multiplying the means gives 80 m and reverses the
    comparison with 100 m at 300 drones.
    """
    sizes      = (100, 300)
    statistics = {
        "extent_m"                : {"flocking": readings([200.0, 250.0], sizes)},
        "speed_correlation_ratio" : {"flocking": readings([0.4, 0.4], sizes)}
    }
    trend  = SpeedTrend(p=0.4, rho=-0.1)
    legacy = sample_sweep(sizes=sizes, speed_corr=trend, statistics=statistics)
    assert "cannot show the length growing" in legacy.criticality

    statistics["speed_correlation_m"] = {"flocking": readings([110.0, 100.0], sizes)}
    measured = sample_sweep(sizes=sizes, speed_corr=trend, statistics=statistics)
    assert "110 m at 100 drones and 100 m at 300" in measured.criticality
    assert "does not grow" in measured.criticality


def test_empty_sweep_reports_missing_measurements():
    """
    Asserts that an empty `StillAir` record returns clean fallback text for
    every region without raising.
    """
    regions = StillAir().regions

    assert set(regions) == {
        "alignment", "anisotropy", "connectivity", "correlation",
        "criticality", "group_speed", "run", "scaling",
        "shape", "spacing", "sweep_limits", "turning_wave"
    }
    assert "did not record neighbor directions" in regions["anisotropy"]
    assert "too little to weigh" in regions["criticality"]
    assert "no measurements" in regions["sweep_limits"]
    assert "no run summary" in regions["run"]
    assert "no measurements" in regions["scaling"]
    for key in (
        "alignment", "connectivity", "correlation", "group_speed",
        "shape", "spacing", "turning_wave"
    ):
        assert "recorded no" in regions[key]


@mark.parametrize(
    ("changed", "claim", "region"),
    [
        param(
            {"runs": {"10": SweepRun(duration_s=620.0, seeds=1)}},
            "wider than 1 seed shows is outside what it measured",
            "sweep_limits",
            id = "reach"
        ),
        param(
            {"runs": {"10": SweepRun(duration_s=620.0, seeds=1)}},
            "`mise measure` averages the single seed for every statistic",
            "run",
            id = "seed-summary"
        ),
        param(
            {
                "settings": SweepSettings.from_defaults().model_copy(
                    update = {"neighbors": 1}
                )
            },
            "read each drone's 1 nearest neighbor, the radio",
            "run",
            id = "neighbors"
        ),
        param(
            {"speed_by_size": SpeedTrend(p=0.5, rho=0.1)},
            "across the 1 flight, where starlings show none",
            "group_speed",
            id = "flights"
        )
    ]
)
def test_a_count_of_one_takes_its_noun_in_the_singular(
    changed : dict[str, object],
    claim   : str,
    region  : str
):
    """
    Asserts that a sweep of one seed at one size, of one nearest neighbor,
    or of one flight behind its speed correlation states each count with its
    noun in the singular.
    """
    single = {
        "flocking" : readings([0.8], [10], seeds=[1]),
        CONTROL    : readings([0.8], [10], seeds=[1])
    }
    sweep = sample_sweep(
        sizes      = (10,),
        statistics = {"group_speed_m_s": single, "polarization": single}
    ).model_copy(update=changed)

    assert claim in sweep.regions[region]


def test_equal_endpoints_do_not_hide_intermediate_readings():
    """
    Pins the range across sizes when both endpoints round alike.
    """
    points = (
        SweepPoint(mean=0.86, size=10),
        SweepPoint(mean=0.7, size=30),
        SweepPoint(mean=0.861, size=100)
    )
    sweep = sample_sweep(
        sizes      = (10, 30, 100),
        statistics = {
            "group_speed_m_s" : {"flocking": points},
            "polarization"    : {"flocking": points, CONTROL: points}
        }
    )
    assert sweep.alignment.count("ranges from 0.70 to 0.86") == 2
    assert "ranges from 0.70 to 0.86 m/s" in sweep.group_speed


def test_even_density_and_decimal_error_boundaries():
    """
    Pins both sides of the two-error boundary and equality with the core.
    """
    even = SweepPoint(error=0.1, mean=1.0, size=10)
    assert border_verdict([even]) == "equal to an even density of 1"
    for mean, side in ((0.8, "below"), (1.2, "above")):
        point   = SweepPoint(error=0.1, mean=mean, size=10)
        verdict = border_verdict([point])
        assert f"{side} an even density by at least 2 standard errors" in verdict
        assert f"at or {side}" in border_verdict([even, point])
        sparse = sample_sweep(
            sizes      = (10,),
            statistics = {
                "spacing_m"      : {"flocking": (SweepPoint(mean=90, size=10),)},
                "border_density" : {"flocking": (point,)}
            }
        )
        assert "within two standard errors" in sparse.spacing


def test_group_speed_covers_flight_counts_and_confinement():
    """
    Asserts that `group_speed` reports total flight counts when seeds are
    recorded, falls back cleanly without them or without rank correlation,
    distinguishes confined from size-dependent speed below a p-value of
    0.05, and draws neither conclusion from 0.05 up.
    """
    undecided = sample_sweep(
        sizes      = (10, 30),
        speed_corr = SpeedTrend(p=0.4, rho=-0.10),
        statistics = {
            "group_speed_m_s": {
                "flocking": (
                    SweepPoint(mean=9.43, seeds=10, size=10),
                    SweepPoint(mean=9.43, seeds=10, size=30)
                )
            }
        }
    ).group_speed
    assert "holds at 9.43 m/s from 10 to 30 drones" in undecided
    assert "across the 20 flights" in undecided
    assert undecided.endswith(
        "At a p-value of 0.40, the sweep does not show whether the flock's speed "
        "depends on its size."
    )

    borderline_p = sample_sweep(
        sizes      = (10, 30),
        speed_corr = SpeedTrend(p=0.05, rho=-0.50),
        statistics = {
            "group_speed_m_s": {
                "flocking": (
                    SweepPoint(mean=9.43, size=10),
                    SweepPoint(mean=9.00, size=30)
                )
            }
        }
    ).group_speed
    assert "falls from 9.43 m/s at 10 drones to 9.00 m/s at 30" in borderline_p
    assert borderline_p.endswith(
        "At a p-value of 0.05, the sweep does not show whether the flock's speed "
        "depends on its size."
    )

    small_rho = sample_sweep(
        sizes      = (10, 30),
        speed_corr = SpeedTrend(p=0.049, rho=-0.10),
        statistics = {
            "group_speed_m_s": {
                "flocking": (
                    SweepPoint(mean=9.43, size=10),
                    SweepPoint(mean=9.40, size=30)
                )
            }
        }
    ).group_speed
    assert "so it does not show the speed confined." in small_rho

    borderline_rho = sample_sweep(
        sizes      = (10, 30),
        speed_corr = SpeedTrend(p=0.01, rho=-0.13),
        statistics = {
            "group_speed_m_s": {
                "flocking": (
                    SweepPoint(mean=9.43, size=10),
                    SweepPoint(mean=9.40, size=30)
                )
            }
        }
    ).group_speed
    assert "so it does not show the speed confined." in borderline_rho

    legacy = sample_sweep(
        sizes      = (10, 3000),
        speed_corr = SpeedTrend(p=0.0, rho=-0.9422),
        statistics = {
            "group_speed_m_s": {
                "flocking": (
                    SweepPoint(mean=9.4256, size=10),
                    SweepPoint(mean=8.4539, size=3000)
                )
            }
        }
    ).group_speed
    assert "across the flights that measured a speed" in legacy
    assert "$`-0.94`$" in legacy
    assert "[^cavagna2022]" in legacy
    assert "Its speed falls in rank with its size where a starling" in legacy

    single_no_corr = sample_sweep(
        sizes      = (10,),
        speed_corr = None,
        statistics = {"group_speed_m_s": {"flocking": (SweepPoint(mean=9.5, size=10),)}}
    ).group_speed
    assert single_no_corr == "The flock's mean speed reads 9.50 m/s at 10 drones."

    no_p = sample_sweep(
        sizes      = (10, 100),
        speed_corr = SpeedTrend(p=None, rho=1.0),
        statistics = {
            "group_speed_m_s": {
                "flocking": (
                    SweepPoint(mean=9.0, seeds=1, size=10),
                    SweepPoint(mean=10.0, seeds=1, size=100)
                )
            }
        }
    ).group_speed
    assert no_p.endswith("The sweep supplies no p-value for this correlation.")


def test_helpers_format_lists_ratios_spans_and_directions():
    """
    Asserts the formatting of English lists, rank readings, aspect ratios,
    rounded spans, and direction verbs.
    """
    assert oxford([]) == ""
    assert oxford(["10"]) == "10"
    assert oxford(["10", "30"]) == "10 and 30"
    assert oxford(["10", "30", "100"]) == "10, 30, and 100"
    assert rank_reading(0, None, None) == "unread"
    assert rank_reading(1, None, 0.4) == "0.4000 (SE unavailable, 1)"
    assert rank_reading(3, 0.01, 0.5) == "0.5000 ± 0.0100 (3)"
    assert ratio_text(9.4) == "9.4"
    assert ratio_text(10.0) == "10"
    assert ratio_text(24.2) == "24"
    assert rounded_span(0.131, 0.134) == "0.13"
    assert rounded_span(0.13, 0.15) == "0.13 to 0.15"
    assert shift_verb(0.86, 0.73) == "falls"
    assert shift_verb(0.73, 0.86) == "rises"
    assert shift_verb(0.861, 0.864) == "holds"


def test_incomplete_controls_compare_only_paired_sizes():
    """
    Pins the comparison where controls are missing at both ends, at the
    exact combined standard error in the wave comparison.
    """
    sizes    = (10, 100, 300, 1000)
    points   = tuple(SweepPoint(error=3, mean=30, size=size) for size in sizes)
    controls = tuple(SweepPoint(error=4, mean=25, size=size) for size in (100, 300))
    flights  = {"flocking": points, CONTROL: controls}
    sweep    = sample_sweep(
        sizes      = sizes,
        statistics = {
            "polarization"            : flights,
            "speed_correlation_ratio" : {
                "flocking" : points,
                CONTROL    : (SweepPoint(mean=24, size=10), *controls)
            },
            "wave_speed_m_s"          : flights
        }
    )
    assert "within their standard errors at 100 and 300 drones" in sweep.turning_wave
    assert "every size" not in sweep.turning_wave
    assert "across the paired sizes of 100 and 300 drones" in sweep.alignment
    assert (
        "24.00 to 25.00 at 10 and 100 drones and 25.00 at 300, leaving"
        in sweep.correlation
    )
    assert "at 300 drones, the largest size both flights measured" in sweep.correlation


def test_run_and_border_read_the_settings_the_sweep_recorded():
    """
    Asserts that the settling, the cap, the spans, the pilot, and the
    α-shape's scale come from the sweep's own settings, a recorded scale
    read in place of the one its launch spacing sets, and that a sweep saved
    before the scale was recorded reads the one its spacing sets.
    """
    settings = SweepSettings(
        alpha_m     = 50.0,
        longest_s   = 590.0,
        pilot_s     = 90.0,
        pilot_seeds = 1,
        settled_s   = 30.0,
        spacing_m   = 20.0,
        spans       = 8.0
    )
    recorded = sample_sweep(
        settings   = settings,
        sizes      = (10,),
        statistics = {
            "spacing_m"      : {"flocking": (SweepPoint(mean=50.0, size=10),)},
            "border_density" : {"flocking": (SweepPoint(mean=1.4, size=10),)}
        }
    )
    assert "the first 30 s of it settling" in recorded.run_summary
    assert "which the 590 s cap holds below 8 of" in recorded.run_summary
    assert "Each pilot lasted 90 s over 1 seed." in recorded.run_summary
    assert "narrower than 2.5 launch spacings of 20 m, 50 m." in recorded.run_summary
    assert "within the α-shape's 50 m" in recorded.spacing

    unscaled = recorded.model_copy(
        update = {"settings": settings.model_copy(update={"alpha_m": None})}
    )
    assert "narrower than 3 launch spacings of 20 m, 60 m." in unscaled.run_summary
    assert "within the α-shape's 60 m" in unscaled.spacing


def test_run_summary_reports_lengths_spans_caps_and_seeds():
    """
    Asserts that `run_summary` covers uniform and varying durations, full,
    partial, and absent caps, unread relaxation times, and seed summaries
    across legacy sweeps, full sweeps, and partial-seed sweeps.
    """
    legacy = sample_sweep(
        runs = {
            "10" : SweepRun(
                autocorrelation_s = 6.0,
                duration_s        = 620.0,
                rearrangement_s   = 150.0
            ),
            "30" : SweepRun(
                autocorrelation_s = 10.0,
                duration_s        = 620.0,
                rearrangement_s   = 120.0
            )
        },
        sizes      = (10, 30),
        statistics = {
            "rearrangement_s": {
                "flocking": (
                    SweepPoint(mean=300.0, size=10),
                    SweepPoint(mean=200.0, size=30)
                )
            }
        }
    ).run_summary
    assert (
        "beside the same launches flown again with the speed slot commanding each "
            "drone the cruise speed."
        in legacy
    )
    assert "Each size flew a run of 620 s, the first 20 s of it settling" in legacy
    assert (
        "holds below 10 of the slower relaxation time the pilot read at every size"
        in legacy
    )
    assert "4.0 of it at 10 drones and 5.0 at 30" in legacy
    assert "it spans 2.0 and 3.0. The pilot behind each reading flew 2 seeds" in legacy
    assert "This sweep did not record the seeds behind each mean." in legacy

    all_ok = sample_sweep(
        runs = {
            "10": SweepRun(
                autocorrelation_s = 10.0,
                duration_s        = 140.0,
                rearrangement_s   = 5.0,
                seeds             = 1
            )
        },
        settings   = SweepSettings.from_defaults(),
        sizes      = (10,),
        statistics = {
            "polarization": {
                "flocking" : (SweepPoint(mean=0.8, seeds=1, size=10),),
                CONTROL    : (SweepPoint(mean=0.8, seeds=1, size=10),)
            }
        }
    ).run_summary
    assert "1 seed each, beside the same seed in the fixed-speed control." in all_ok
    assert "cap" not in all_ok
    assert "spans 12.0 of the slower relaxation time at 10 drones" in all_ok
    assert "The flock's means include the single seed." in all_ok

    unread_first = sample_sweep(
        runs = {
            "10"  : SweepRun(
                autocorrelation_s = None,
                duration_s        = 140.0,
                rearrangement_s   = None,
                seeds             = 2
            ),
            "30"  : SweepRun(
                autocorrelation_s = 5.0,
                duration_s        = 140.0,
                rearrangement_s   = 10.0,
                seeds             = 2
            ),
            "100" : SweepRun(
                autocorrelation_s = 5.0,
                duration_s        = 140.0,
                rearrangement_s   = 20.0,
                seeds             = 2
            )
        },
        sizes = (10, 30, 100)
    ).run_summary
    assert (
        "spans unread at 10 drones, 12.0 of the slower relaxation time at 30, "
            "and 6.0 at 100"
        in unread_first
    )
    assert "unread of" not in unread_first

    all_unread = sample_sweep(
        runs = {
            "10" : SweepRun(
                autocorrelation_s = None,
                duration_s        = 140.0,
                rearrangement_s   = None,
                seeds             = 1
            ),
            "30" : SweepRun(
                autocorrelation_s = None,
                duration_s        = 140.0,
                rearrangement_s   = None,
                seeds             = 8
            )
        },
        sizes = (10, 30)
    ).run_summary
    assert "with 1 seed at 10 drones and 8 at 30, beside the same seeds" in all_unread
    assert "spans unread at 10 drones and unread at 30" in all_unread

    short_uncapped = sample_sweep(
        runs = {
            "10": SweepRun(
                autocorrelation_s = 5.0,
                duration_s        = 140.0,
                rearrangement_s   = 20.0,
                seeds             = 10
            )
        },
        sizes = (10,)
    ).run_summary
    assert "cap" not in short_uncapped
    assert "spans 6.0 of the slower relaxation time at 10 drones" in short_uncapped

    exact_ten = sample_sweep(
        runs = {
            "10": SweepRun(
                autocorrelation_s = 5.0,
                duration_s        = 620.0,
                rearrangement_s   = 60.0,
                seeds             = 10
            )
        },
        sizes = (10,)
    ).run_summary
    assert "cap" not in exact_ten
    assert "spans 10.0 of the slower relaxation time at 10 drones" in exact_ten

    partial = sample_sweep(
        runs = {
            "10" : SweepRun(
                autocorrelation_s = None,
                duration_s        = 620.0,
                rearrangement_s   = 150.0,
                seeds             = 10
            ),
            "30" : SweepRun(
                autocorrelation_s = None,
                duration_s        = 220.0,
                rearrangement_s   = None,
                seeds             = 8
            )
        },
        sizes      = (10, 30),
        statistics = {
            "border_density" : {
                "flocking" : (
                    SweepPoint(mean=1.1, seeds=2, size=10),
                    SweepPoint(mean=1.5, seeds=8, size=30)
                ),
                CONTROL    : (
                    SweepPoint(mean=1.1, seeds=10, size=10),
                    SweepPoint(mean=1.5, seeds=5, size=30)
                )
            },
            "polarization"   : {
                "flocking" : (
                    SweepPoint(mean=0.8, seeds=10, size=10),
                    SweepPoint(mean=0.8, seeds=8, size=30)
                ),
                CONTROL    : (
                    SweepPoint(mean=0.8, seeds=10, size=10),
                    SweepPoint(mean=0.8, seeds=8, size=30)
                )
            }
        }
    ).run_summary
    assert "with 10 seeds at 10 drones and 8 at 30, beside the same seeds" in partial
    assert "The runs lasted 620 s at 10 drones and 220 s at 30 drones" in partial
    assert "holding 10 drones below 10" in partial
    assert "4.0 of it at 10 drones and unread at 30" in partial
    assert "except border density at 10 drones (2)" in partial
    assert "in the control except border density at 30 drones (5)." in partial

    flock_only = sample_sweep(
        sizes      = (10,),
        statistics = {
            "wave_speed_m_s": {
                "flocking" : (SweepPoint(mean=5.0, seeds=9, size=10),),
                CONTROL    : (SweepPoint(mean=4.0, seeds=10, size=10),)
            }
        }
    ).run_summary
    assert "seed counts were turning wave speed at 10 drones (9)." in flock_only
    assert flock_only.endswith("The control's means include all 10 seeds.")

    uncounted_control = sample_sweep(
        sizes      = (10,),
        statistics = {
            "wave_speed_m_s": {
                "flocking" : (SweepPoint(mean=5.0, seeds=9, size=10),),
                CONTROL    : (SweepPoint(mean=4.0, size=10),)
            }
        }
    ).run_summary
    assert uncounted_control.endswith(
        "turning wave speed at 10 drones (9). This sweep did not record "
        "the seeds behind the control's means."
    )

    control_only = sample_sweep(
        runs = {
            "10": SweepRun(
                autocorrelation_s = 5.0,
                duration_s        = 140.0,
                rearrangement_s   = 10.0,
                seeds             = 10
            )
        },
        sizes      = (10,),
        statistics = {
            "polarization"   : {
                "flocking" : (SweepPoint(mean=0.8, seeds=10, size=10),),
                CONTROL    : (SweepPoint(mean=0.8, seeds=10, size=10),)
            },
            "wave_speed_m_s" : {
                "flocking" : (SweepPoint(mean=5.0, seeds=10, size=10),),
                CONTROL    : (SweepPoint(mean=4.0, seeds=7, size=10),)
            }
        }
    ).run_summary
    assert "every flocking statistic, and in the control except" in control_only
    assert "turning wave speed at 10 drones (7)." in control_only

    uncounted_point = sample_sweep(
        sizes      = (10,),
        statistics = {
            "polarization"   : {"flocking": (SweepPoint(mean=0.8, seeds=10, size=10),)},
            "wave_speed_m_s" : {
                "flocking": (SweepPoint(mean=5.0, seeds=None, size=10),)
            }
        }
    ).run_summary
    assert "seeds for every statistic" not in uncounted_point
    assert (
        "This sweep recorded the seeds behind only some of its means and runs, so "
            "no statistic is stated to average every seed."
        in uncounted_point
    )

    unlaunched = sample_sweep(
        runs       = {"10": SweepRun(duration_s=140.0)},
        sizes      = (10,),
        statistics = {"polarization": {"flocking": readings([0.8], [10], seeds=[10])}}
    ).run_summary
    assert "recorded the seeds behind only some of its means and runs" in unlaunched


def test_scaling_table_divides_by_norm_keeps_above_and_marks_unread():
    """
    Asserts that `scaling` divides normal statistics by their norm figure,
    keeps lower-bound norms as measured, marks unread sizes, and appends any
    extra normed statistic in sorted order.
    """
    sweep = StillAir(
        norms = Norms.shipped().root
        | {
            "custom_floor" : Norm(
                above  = True,
                doi    = "10.1/f",
                figure = 2.0,
                system = "starlings",
                unit   = ""
            ),
            "custom_ratio" : Norm(
                doi    = "10.1/c",
                figure = 2.0,
                system = "starlings",
                unit   = ""
            )
        },
        sizes      = (10, 30),
        statistics = {
            "border_density" : {
                "flocking": (
                    SweepPoint(mean=1.059, size=10),
                    SweepPoint(mean=None, size=30)
                )
            },
            "custom_floor"   : {
                "flocking": (
                    SweepPoint(mean=3.0, size=10),
                    SweepPoint(mean=5.0, size=30)
                )
            },
            "custom_ratio"   : {
                "flocking": (
                    SweepPoint(mean=3.0, size=10),
                    SweepPoint(mean=4.0, size=30)
                )
            },
            "polarization"   : {
                "flocking": (
                    SweepPoint(mean=0.8558, size=10),
                    SweepPoint(mean=0.8315, size=30)
                )
            }
        }
    )

    assert sweep.scaling.splitlines() == [
        "| **Statistic** | **10** | **30** |", "|---|---|---|",
        "| `polarization` | 0.89 | 0.87 |", "| `border_density` | 1.06 | unread |",
        "| `custom_floor` | 3.00 | 5.00 |", "| `custom_ratio` | 1.50 | 2.00 |"
    ]


@mark.parametrize(
    ("settings", "summary"),
    [
        param(
            {
                "longest_s" : 600.0,
                "neighbors" : 5,
                "range_m"   : 40.0,
                "settled_s" : 30.0,
                "spacing_m" : 20.0,
                "spans"     : 10.0
            },
            "The figures and the table below come from one run of `thermur fly "
            "sweep` at sizes of 30 drones, beside the same launches flown again "
            "with the speed slot commanding each drone the cruise speed. Each size "
            "flew a run of 630 s, the first 30 s of it settling, which the 600 s "
            "cap holds below 10 of the slower relaxation time the pilot read at "
            "every size. By the pilot's reading, the settled run spans 5.4 of it "
            "at 30 drones, while by the rearrangement time the run itself reads, "
            "it spans unread. Each run was set to span 10 of the slower relaxation "
            "time past the settling. The rearrangement time and the anisotropy "
            "read each drone's 5 nearest neighbors, the radio joins two drones "
            "within 40 m of each other in one group, and the border keeps each "
            "tetrahedron narrower than 3 launch spacings of 20 m, 60 m. This "
            "sweep did not record the seeds behind each mean.",
            id = "recorded"
        ),
        param(
            {
                "longest_s" : 600.0,
                "settled_s" : 30.0,
                "spacing_m" : 20.0,
                "spans"     : 10.0
            },
            "The figures and the table below come from one run of `thermur fly "
            "sweep` at sizes of 30 drones, beside the same launches flown again "
            "with the speed slot commanding each drone the cruise speed. Each size "
            "flew a run of 630 s, the first 30 s of it settling, which the 600 s "
            "cap holds below 10 of the slower relaxation time the pilot read at "
            "every size. By the pilot's reading, the settled run spans 5.4 of it "
            "at 30 drones, while by the rearrangement time the run itself reads, "
            "it spans unread. Each run was set to span 10 of the slower relaxation "
            "time past the settling. The rearrangement time and the anisotropy "
            "read each drone's 7 nearest neighbors, the radio joins two drones "
            "within 50 m of each other in one group, and the border keeps each "
            "tetrahedron narrower than 3 launch spacings of 20 m, 60 m. This "
            "sweep did not record the seeds behind each mean. This sweep did not "
            "record every setting it flew under, so the neighbors read and the "
            "radio's range here are the package's defaults.",
            id = "recorded-before-the-neighbors-and-range"
        ),
        param(
            {
                "longest_s" : 600.0,
                "neighbors" : 5,
                "settled_s" : 30.0,
                "spacing_m" : 20.0,
                "spans"     : 10.0
            },
            "The figures and the table below come from one run of `thermur fly "
            "sweep` at sizes of 30 drones, beside the same launches flown again "
            "with the speed slot commanding each drone the cruise speed. Each size "
            "flew a run of 630 s, the first 30 s of it settling, which the 600 s "
            "cap holds below 10 of the slower relaxation time the pilot read at "
            "every size. By the pilot's reading, the settled run spans 5.4 of it "
            "at 30 drones, while by the rearrangement time the run itself reads, "
            "it spans unread. Each run was set to span 10 of the slower relaxation "
            "time past the settling. The rearrangement time and the anisotropy "
            "read each drone's 5 nearest neighbors, the radio joins two drones "
            "within 50 m of each other in one group, and the border keeps each "
            "tetrahedron narrower than 3 launch spacings of 20 m, 60 m. This "
            "sweep did not record the seeds behind each mean. This sweep did not "
            "record every setting it flew under, so the radio's range here is the "
            "package's default.",
            id = "range-unrecorded"
        ),
        param(
            None,
            "The figures and the table below come from one run of `thermur fly "
            "sweep` at sizes of 30 drones, beside the same launches flown again "
            "with the speed slot commanding each drone the cruise speed. Each size "
            "flew a run of 630 s, the first 20 s of it settling. By the pilot's "
            "reading, the settled run spans 5.5 of it at 30 drones, while by the "
            "rearrangement time the run itself reads, it spans unread. Each run "
            "was set to span 10 of the slower relaxation time past the settling. "
            "The rearrangement time and the anisotropy read each drone's 7 nearest "
            "neighbors, the radio joins two drones within 50 m of each other in "
            "one group, and the border keeps each tetrahedron narrower than 3 "
            "launch spacings of 15 m, 45 m. This sweep did not record the seeds "
            "behind each mean. This sweep did not record the settings it flew "
            "under, so the settling, the cap, the relaxation times a run spans, "
            "the neighbors read, the radio's range, and the launch spacing here "
            "are the package's defaults.",
            id = "unrecorded"
        )
    ]
)
def test_a_run_summary_reads_the_settings_its_sweep_flew_under(
    settings : dict[str, float] | None,
    summary  : str
):
    """
    Asserts that a 630 s run settling for 30 s under a 600 s cap spans 5.4
    of its pilot's 111.1724 s and reads as capped, naming the neighbors,
    the radio's range, and the border's reach it recorded, that a sweep
    recording only some settings validates from its file, keeps each one it
    recorded, and names each one it left out as the package's default, and
    that a sweep recording no settings names the package's defaults as what
    it reads.
    """
    sweep = sample_sweep(
        runs = {
            "30": SweepRun(
                autocorrelation_s = 9.9681,
                duration_s        = 630.0,
                rearrangement_s   = 111.1724
            )
        },
        sizes = (30,)
    )

    assert (
        StillAir.model_validate(sweep.model_dump(mode="json") | {"settings": settings})
        .run_summary
    ) == summary


def test_shape_covers_longer_shorter_and_straddling_norms():
    """
    Asserts that `shape` adjusts its opening comparison and ratio formatting
    across longer, shorter, and norm-straddling aspect ratios.
    """
    longer = sample_sweep(
        sizes      = (10, 3000),
        statistics = {
            "aspect_ratio"        : {
                "flocking": (
                    SweepPoint(mean=44.5338, size=10),
                    SweepPoint(mean=23.7454, size=3000)
                )
            },
            "middle_aspect_ratio" : {
                "flocking": (
                    SweepPoint(mean=6.4295, size=10),
                    SweepPoint(mean=10.621, size=3000)
                )
            }
        }
    ).shape
    assert longer.startswith("The flock is longer than a starling flock, ")
    assert "24 to 45 times its thinnest against the starlings' 5.6" in longer
    assert "6.4 to 10.6, stands at 2.3 to 3.8 times the starlings' 2.8." in longer

    shorter = sample_sweep(
        sizes      = (10,),
        statistics = {
            "aspect_ratio"        : {"flocking": (SweepPoint(mean=3.2, size=10),)},
            "middle_aspect_ratio" : {"flocking": (SweepPoint(mean=2.8, size=10),)}
        }
    ).shape
    assert shorter.startswith("The flock is shorter than a starling flock, ")
    assert "3.2 times its thinnest" in shorter

    straddling = sample_sweep(
        sizes      = (10, 100),
        statistics = {
            "aspect_ratio"        : {
                "flocking": (
                    SweepPoint(mean=4.0, size=10),
                    SweepPoint(mean=8.0, size=100)
                )
            },
            "middle_aspect_ratio" : {
                "flocking": (
                    SweepPoint(mean=2.0, size=10),
                    SweepPoint(mean=3.0, size=100)
                )
            }
        }
    ).shape
    assert straddling.startswith(
        "Across sizes, the flock's longest axis measures 4.0 to 8.0 times its thinnest"
    )

    at_norm = sample_sweep(
        sizes      = (10,),
        statistics = {
            "aspect_ratio"        : {"flocking": (SweepPoint(mean=5.6, size=10),)},
            "middle_aspect_ratio" : {"flocking": (SweepPoint(mean=2.8, size=10),)}
        }
    ).shape
    assert at_norm.startswith(
        "Across sizes, the flock's longest axis measures 5.6 times its thinnest"
    )


@mark.parametrize(
    ("statistics", "region", "claim"),
    [
        param(
            {
                "speed_correlation_ratio": {
                    "flocking" : readings([0.26, 0.18, 0.15], [10, 30, 100]),
                    CONTROL    : readings([0.06, 0.08, None], [10, 30, 100])
                }
            },
            "correlation",
            "reads 0.06 up to 10 drones and 0.08 at 30, leaving the flock's share "
            "0.10 above the control at 30 drones, the largest size both flights "
            "measured.",
            id = "control-gap"
        ),
        param(
            {
                "wave_speed_m_s": {
                    "flocking" : readings(
                        errors = [2.0, 1.0, 5.0],
                        means  = [10.0, 30.0, 60.0],
                        sizes  = [10, 30, 100]
                    ),
                    CONTROL    : readings(
                        errors = [2.0, None, 5.0],
                        means  = [11.0, None, 58.0],
                        sizes  = [10, 30, 100]
                    )
                }
            },
            "turning_wave",
            "The control reads the same speeds within their standard errors at 10 "
            "and 100 drones, each size both flights measured, so this estimator",
            id = "wave-agreement"
        ),
        param(
            {
                "polarization": {
                    "flocking" : readings([0.86, None, 0.73], [10, 30, 100]),
                    CONTROL    : readings([0.87, 0.80, None], [10, 30, 100])
                }
            },
            "alignment",
            "The flock holds a polarization of 0.86 at 10 drones and falls to 0.73 "
            "at 100, below the starlings' $`0.96 \\pm 0.03`$ at every measured "
            "size. The control reads 0.87 at 10 drones, so commanding every drone "
            "the cruise speed changes how well the flock aligns by 0.01.",
            id = "polarization"
        ),
        param(
            {
                "polarization": {
                    "flocking" : readings([0.86, 0.80, 0.73], [10, 30, 100]),
                    CONTROL    : readings([0.87, 0.75, None], [10, 30, 100])
                }
            },
            "alignment",
            "The control falls to 0.75 at 30 drones, so commanding every drone the "
            "cruise speed changes how well the flock aligns by at most 0.05 at the "
            "sizes both flights measured.",
            id = "polarization-control"
        ),
        param(
            {"spacing_m": {"flocking": readings([90.0, None, 60.0], [10, 30, 100])}},
            "spacing",
            "outside the outdoor drone flock's 12 to 30 m at every measured size.",
            id = "spacing"
        )
    ]
)
def test_a_region_claims_only_the_sizes_its_flights_measured(
    claim      : str,
    region     : str,
    statistics : dict[str, dict[str, tuple[SweepPoint, ...]]]
):
    """
    Asserts that a sweep missing a reading at one of its sizes names the
    sizes a comparison holds at, so the last measured pair never reads as
    the largest size and agreement among the pairs never as every size.
    """
    sweep = sample_sweep(sizes=(10, 30, 100), statistics=statistics)

    assert claim in sweep.regions[region]


def test_slope_requires_a_nonnegative_standard_error():
    """
    Pins that a slope can be negative while its standard error cannot.
    """
    with raises(ValidationError, match="error"):
        SweepSlope(error=-0.1, slope=-0.2)


def test_spacing_covers_norm_membership_and_border_density_regimes():
    """
    Asserts that `spacing` classifies sizes against the outdoor drone norm
    and the α-shape radius, reports seed counts and uncertainties at sparse
    sizes, and distinguishes dense border regimes.
    """
    mixed = sample_sweep(
        sizes      = (10, 30, 100, 300),
        statistics = {
            "border_density" : {
                "flocking": (
                    SweepPoint(
                        error = 0.5921,
                        mean  = 1.059,
                        seeds = 2,
                        size  = 10
                    ),
                    SweepPoint(
                        error = 0.1,
                        mean  = 2.5,
                        seeds = 10,
                        size  = 30
                    ),
                    SweepPoint(
                        error = 0.0972,
                        mean  = 0.5923,
                        seeds = 10,
                        size  = 100
                    ),
                    SweepPoint(
                        error = 0.0987,
                        mean  = 0.5081,
                        seeds = 10,
                        size  = 300
                    )
                )
            },
            "spacing_m"      : {
                "flocking": (
                    SweepPoint(mean=99.2218, size=10),
                    SweepPoint(mean=46.617, size=30),
                    SweepPoint(mean=21.9491, size=100),
                    SweepPoint(mean=14.191, size=300)
                )
            }
        }
    ).spacing
    assert "falls from 99 m at 10 drones to 14 m at 300" in mixed
    assert "inside the outdoor drone flock's 12 to 30 m at 100 and 300 drones." in mixed
    assert (
        "$`1.06 \\pm 0.59`$ across 2 of the 10 seeds, within two standard errors "
            "of an even density, a reading of the α rather than of the flock."
        in mixed
    )
    assert "$`2.50 \\pm 0.10`$ across all 10 seeds." in mixed
    assert (
        "reads 0.59 and 0.51, each below an even density by at least 4 standard errors"
        in mixed
    )

    sparse_edges = sample_sweep(
        runs = {
            "10" : SweepRun(duration_s=140.0),
            "30" : SweepRun(duration_s=140.0)
        },
        sizes      = (10, 30),
        statistics = {
            "border_density" : {
                "flocking": (
                    SweepPoint(
                        error = None,
                        mean  = None,
                        seeds = 0,
                        size  = 10
                    ),
                    SweepPoint(
                        error = None,
                        mean  = 1.4,
                        seeds = 1,
                        size  = 30
                    )
                )
            },
            "spacing_m"      : {
                "flocking": (
                    SweepPoint(mean=90.0, size=10),
                    SweepPoint(mean=60.0, size=30)
                )
            }
        }
    ).spacing
    assert "outside the outdoor drone flock's 12 to 30 m at every size." in sparse_edges
    assert "the border is unread." in sparse_edges
    assert "the border reads 1.40 across 1 seed." in sparse_edges

    dense_above = sample_sweep(
        sizes      = (100,),
        statistics = {
            "border_density" : {
                "flocking": (SweepPoint(error=0.05, mean=1.4, size=100),)
            },
            "spacing_m"      : {"flocking": (SweepPoint(mean=20.0, size=100),)}
        }
    ).spacing
    assert "reads 20 m at 100 drones" in dense_above
    assert dense_above.endswith(
        "reads 1.40, above an even density by at least 8 standard errors, "
        "matching the denser border of a starling flock."
    )

    dense_low_sigma = sample_sweep(
        sizes      = (100,),
        statistics = {
            "border_density" : {
                "flocking": (SweepPoint(error=0.5, mean=0.8, size=100),)
            },
            "spacing_m"      : {"flocking": (SweepPoint(mean=20.0, size=100),)}
        }
    ).spacing
    assert dense_low_sigma.endswith(
        "reads 0.80, below an even density, though two standard errors do not "
        "support that."
    )

    dense_mixed_sigma = sample_sweep(
        sizes      = (100, 300, 1000),
        statistics = {
            "border_density" : {
                "flocking": (
                    SweepPoint(error=0.05, mean=1.4, size=100),
                    SweepPoint(error=0.5, mean=1.02, size=300),
                    SweepPoint(error=None, mean=1.3, size=1000)
                )
            },
            "spacing_m"      : {
                "flocking": (
                    SweepPoint(mean=20.0, size=100),
                    SweepPoint(mean=15.0, size=300),
                    SweepPoint(mean=10.0, size=1000)
                )
            }
        }
    ).spacing
    assert dense_mixed_sigma.endswith(
        "reads 1.40, 1.02, and 1.30, above an even density, though two standard "
        "errors do not support that at every size."
    )

    dense_lone_seed = sample_sweep(
        sizes      = (100,),
        statistics = {
            "border_density" : {"flocking": (SweepPoint(mean=0.4, seeds=1, size=100),)},
            "spacing_m"      : {"flocking": (SweepPoint(mean=20.0, size=100),)}
        }
    ).spacing
    assert "though two standard errors do not support that." in dense_lone_seed
    assert "denser than the border" not in dense_lone_seed

    dense_straddling = sample_sweep(
        sizes      = (100, 300),
        statistics = {
            "border_density" : {
                "flocking": (
                    SweepPoint(error=0.05, mean=0.8, size=100),
                    SweepPoint(error=0.05, mean=1.2, size=300)
                )
            },
            "spacing_m"      : {
                "flocking": (
                    SweepPoint(mean=20.0, size=100),
                    SweepPoint(mean=15.0, size=300)
                )
            }
        }
    ).spacing
    assert "straddling an even density of 1." in dense_straddling

    dense_unread = sample_sweep(
        sizes      = (100,),
        statistics = {"spacing_m": {"flocking": (SweepPoint(mean=20.0, size=100),)}}
    ).spacing
    assert "border" not in dense_unread

    dense_exact_two = sample_sweep(
        sizes      = (100,),
        statistics = {
            "border_density" : {
                "flocking": (SweepPoint(error=0.125, mean=0.75, size=100),)
            },
            "spacing_m"      : {"flocking": (SweepPoint(mean=20.0, size=100),)}
        }
    ).spacing
    assert (
        "reads 0.75, below an even density by at least 2 standard errors,"
        in dense_exact_two
    )
    assert "each" not in dense_exact_two

    holding_spacing = sample_sweep(
        sizes      = (100, 300),
        statistics = {
            "spacing_m": {
                "flocking": (
                    SweepPoint(mean=20.0, size=100),
                    SweepPoint(mean=20.0, size=300)
                )
            }
        }
    ).spacing
    assert "holds at 20 m from 100 to 300 drones" in holding_spacing

    sparse_single_seed = sample_sweep(
        runs = {
            "10" : SweepRun(duration_s=140.0, seeds=1),
            "30" : SweepRun(duration_s=140.0, seeds=10)
        },
        sizes      = (10, 30),
        statistics = {
            "border_density" : {
                "flocking": (
                    SweepPoint(
                        error = None,
                        mean  = 1.4,
                        seeds = 1,
                        size  = 10
                    ),
                    SweepPoint(
                        error = 0.25,
                        mean  = 1.5,
                        seeds = 10,
                        size  = 30
                    )
                )
            },
            "spacing_m"      : {
                "flocking": (
                    SweepPoint(mean=90.0, size=10),
                    SweepPoint(mean=60.0, size=30)
                )
            }
        }
    ).spacing
    assert "the border reads 1.40 across the single seed." in sparse_single_seed
    assert (
        "$`1.50 \\pm 0.25`$ across all 10 seeds, within two standard errors"
        in sparse_single_seed
    )

    sparse_lone_seed = sample_sweep(
        sizes      = (10,),
        statistics = {
            "border_density" : {"flocking": (SweepPoint(mean=1.4, seeds=1, size=10),)},
            "spacing_m"      : {"flocking": (SweepPoint(mean=90.0, size=10),)}
        }
    ).spacing
    assert sparse_lone_seed.endswith(
        "the border reads 1.40 across 1 of the 10 seeds, a reading of the α "
        "rather than of the flock."
    )

    at_alpha = sample_sweep(
        sizes      = (100,),
        statistics = {
            "border_density" : {
                "flocking": (SweepPoint(error=0.05, mean=1.4, size=100),)
            },
            "spacing_m"      : {"flocking": (SweepPoint(mean=45.0, size=100),)}
        }
    ).spacing
    assert "within the α-shape's 45 m, the border reads 1.40" in at_alpha
    assert "apart against" not in at_alpha


@mark.parametrize(
    ("error", "verdict"),
    [
        param(
            0.25,
            "the border reads 0.50, each below an even density by at least 2 "
            "standard errors, so the core is denser",
            id = "exactly-two"
        ),
        param(
            0.26,
            "the border reads 0.50, below an even density, so the core is denser",
            id = "under-two"
        )
    ]
)
def test_a_border_two_standard_errors_under_even_reads_as_at_least_two(
    error   : float,
    verdict : str
):
    """
    Asserts that a border density exactly two standard errors below an even
    density reads as at least two, never as more than two, and that one
    short of two states no count.
    """
    spacing = sample_sweep(
        sizes      = (100,),
        statistics = {
            "border_density" : {"flocking": readings([0.5], [100], errors=[error])},
            "spacing_m"      : {"flocking": readings([20.0], [100])}
        }
    ).spacing

    assert verdict in spacing


@mark.parametrize(
    ("runs", "reach"),
    [
        param(
            None,
            "The sweep's sizes stop at 3,000 drones and its seeds at 10 a size, so "
            "a trend past 3,000 or a spread across launches wider than 10 seeds "
            "show is outside what it measured.",
            id = "counted"
        ),
        param(
            {
                "10"   : SweepRun(duration_s=140.0, seeds=10),
                "3000" : SweepRun(duration_s=140.0)
            },
            "The sweep's sizes stop at 3,000 drones, so a trend past 3,000 is "
            "outside what it measured, and so is a spread across launches wider "
            "than its seeds show, whose count this sweep did not record.",
            id = "uncounted"
        )
    ]
)
def test_the_reach_names_the_largest_size_and_the_seeds_the_sweep_recorded(
    reach : str,
    runs  : dict[str, SweepRun] | None
):
    """
    Asserts that `reach` names the largest size the sweep flew and the most
    seeds a size launched, and states no seed count where a run recorded
    none.
    """
    assert sample_sweep(runs=runs, sizes=(10, 3000)).reach == reach


def test_spacing_reports_border_density_without_spacing():
    """
    Pins the border reading when only the spacing measurements are missing.
    """
    sweep = sample_sweep(
        sizes      = (10,),
        statistics = {"border_density": {"flocking": (SweepPoint(mean=1.4, size=10),)}}
    )
    assert sweep.spacing == (
        "This sweep recorded no spacing measurements. "
        "At 10 drones, the border reads 1.40."
    )


def test_the_border_reads_the_launch_spacing_its_sweep_flew_under():
    """
    Asserts that the α-shape's radius the spacing paragraph sets neighbors
    against is three of the launch spacings the sweep recorded.
    """
    spacing = sample_sweep(
        settings = SweepSettings(
            longest_s = 600.0,
            neighbors = 7,
            range_m   = 50.0,
            settled_s = 20.0,
            spacing_m = 20.0,
            spans     = 10.0
        ),
        sizes      = (100,),
        statistics = {
            "border_density" : {"flocking": readings([0.8], [100], errors=[0.05])},
            "spacing_m"      : {"flocking": readings([50.0], [100])}
        }
    ).spacing

    assert "where neighbors sit within the α-shape's 60 m" in spacing


def test_the_run_digest_moves_with_a_saved_norm_no_region_reads():
    """
    Asserts that two sweeps differing only in the polarization norm saved
    beside them render every region alike when set against the norms the
    package ships, except the run's, which its digest alone sets apart, so a
    saved norm the site's widget divides by drifts the page.
    """
    shipped = Norms.shipped().root
    saved   = sample_sweep(
        sizes      = (10,),
        statistics = {"polarization": {"flocking": readings([0.8], [10])}}
    )
    lowered = shipped["polarization"].model_copy(update={"figure": 0.9})
    moved   = saved.model_copy(update={"norms": shipped | {"polarization": lowered}})
    stale   = saved.against(shipped)
    fresh   = moved.against(shipped)

    assert [name for name in stale if stale[name] != fresh[name]] == ["run"]
    assert stale["run"].split("<!--")[0] == fresh["run"].split("<!--")[0]


@mark.parametrize(
    ("region", "statistic", "described"),
    [
        param(
            "alignment",
            "polarization",
            "so commanding every drone the cruise speed changes how well the flock "
            "aligns by 0.05.",
            id = "alignment"
        ),
        param(
            "correlation",
            "speed_correlation_ratio",
            "The control, whose speed slot commands every drone the cruise speed, "
            "reads 0.40 at 100 drones",
            id = "correlation"
        ),
        param(
            "run",
            "polarization",
            "beside the same seeds flown again with the speed slot commanding each "
            "drone the cruise speed.",
            id = "run"
        )
    ]
)
def test_the_control_is_described_by_the_speed_it_commands(
    described : str,
    region    : str,
    statistic : str
):
    """
    Asserts that each paragraph naming the control describes it by the
    cruise speed its speed slot commands, never as a speed held fixed, since
    the plant carries each drone's velocity toward that command and leaves
    the speed it flies free to differ, and attributes the spread of its
    measured speeds to no cause the sweep leaves unmeasured.
    """
    text = sample_sweep(
        sizes      = (100,),
        statistics = {
            statistic: {
                "flocking" : readings([0.45], [100]),
                CONTROL    : readings([0.40], [100])
            }
        }
    ).regions[region]

    assert described in text
    assert not {"fixed", "held", "holding", "noise"} & set(
        text.replace(",", "").split()
    )


def test_turning_wave_covers_band_positions_and_control_agreement():
    """
    Asserts that `turning_wave` classifies the crossing speed against the
    starling range and compares the flock against the control within and
    outside their combined standard errors.
    """
    mixed = sample_sweep(
        sizes      = (10, 30, 300),
        slopes     = {"wave_speed_m_s": SweepSlope(error=0.0333, slope=0.5634)},
        statistics = {
            "wave_speed_m_s": {
                "flocking" : (
                    SweepPoint(error=1.3, mean=4.9, size=10),
                    SweepPoint(error=1.8, mean=6.8, size=30),
                    SweepPoint(error=4.5, mean=38.0, size=300)
                ),
                CONTROL    : (
                    SweepPoint(error=1.6, mean=3.4, size=10),
                    SweepPoint(error=0.4, mean=4.2, size=30),
                    SweepPoint(error=3.4, mean=35.4, size=300)
                )
            }
        }
    ).turning_wave
    assert "rises from 5 m/s at 10 drones to 38 m/s at 300" in mixed
    assert "$`0.56 \\pm 0.03`$" in mixed
    assert "within the starlings' 20 to 40 m/s at 300 drones." in mixed
    assert "same speeds within their standard errors at 10 and 300 drones" in mixed
    assert "while reading 4 m/s at 30" in mixed
    assert "says nothing yet on information transfer." in mixed

    crossing_all_same = sample_sweep(
        sizes      = (10, 3000),
        statistics = {
            "wave_speed_m_s": {
                "flocking" : (
                    SweepPoint(error=2.0, mean=10.0, size=10),
                    SweepPoint(error=5.0, mean=60.0, size=3000)
                ),
                CONTROL    : (
                    SweepPoint(error=2.0, mean=11.0, size=10),
                    SweepPoint(error=5.0, mean=58.0, size=3000)
                )
            }
        }
    ).turning_wave
    assert "crosses the starlings' 20 to 40 m/s between sizes." in crossing_all_same
    assert "same speeds within their standard errors at every size" in crossing_all_same

    below_all_diff = sample_sweep(
        sizes      = (10,),
        statistics = {
            "wave_speed_m_s": {
                "flocking" : (SweepPoint(error=1.0, mean=10.0, size=10),),
                CONTROL    : (SweepPoint(error=1.0, mean=2.0, size=10),)
            }
        }
    ).turning_wave
    assert "stays below the starlings' 20 to 40 m/s." in below_all_diff
    assert "The control reads 2 m/s at 10." in below_all_diff

    above_no_ctrl = sample_sweep(
        sizes      = (100,),
        statistics = {
            "wave_speed_m_s": {
                "flocking": (SweepPoint(error=1.0, mean=55.0, size=100),)
            }
        }
    ).turning_wave
    assert "100 drones and stays above the starlings' 20 to 40 m/s." in above_no_ctrl
    assert "control" not in above_no_ctrl

    quadrature_gap = sample_sweep(
        sizes      = (10, 100),
        statistics = {
            "wave_speed_m_s": {
                "flocking" : (
                    SweepPoint(error=3.0, mean=30.0, size=10),
                    SweepPoint(error=3.0, mean=30.0, size=100)
                ),
                CONTROL    : (
                    SweepPoint(error=4.0, mean=24.0, size=10),
                    SweepPoint(error=4.0, mean=24.0, size=100)
                )
            }
        }
    ).turning_wave
    assert "holds at 30 m/s from 10 to 100 drones" in quadrature_gap
    assert "The control reads 24 m/s at 10 and 24 m/s at 100." in quadrature_gap
    assert "same speeds" not in quadrature_gap
