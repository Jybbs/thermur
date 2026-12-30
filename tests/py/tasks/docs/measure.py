"""
Pins what `docs:measure` writes and prints, meaning the trials and the sweep
of the run its argument names, each written where its page's charts read it
and only where the run saved it, failing on a run that saved neither.
"""

from collections.abc import Callable
from contextlib      import nullcontext
from json            import dumps, loads
from math            import sqrt
from pathlib         import Path
from pytest          import CaptureFixture, Config, MonkeyPatch, mark, param, raises
from types           import ModuleType

from thermur.docs import measured


def test_the_archived_sweep_scales_only_errors_with_known_counts(
    load_task    : Callable[[str], ModuleType],
    monkeypatch  : MonkeyPatch,
    pytestconfig : Config,
    tmp_path     : Path
):
    """
    Restores the original flock and control errors from b3daca941804.
    Pins the sample factor at every control point with ten readings, the
    population errors elsewhere, and the entire file against regeneration.
    """
    errors = {
        "aspect_ratio"            : (
            [6.0105, 4.9773, 3.2148, 0.6854, 1.262, 1.0912],
            [8.0328, 4.2875, 3.4613, 0.3475, 0.2353, 0.1434]
        ),
        "autocorrelation_s"       : (
            [3.2927, 1.6981, 0.7307, 0.3041, 0.4923, 0.265],
            [3.4684, 2.4078, 1.3062, 0.1347, 0.0443, 0.0589]
        ),
        "border_density"          : (
            [0.5921, 0.6195, 0.0972, 0.0987, 0.0794, 0.0304],
            [4.5761, 24.3296, 0.109, 0.2366, 0.0413, 0.0391]
        ),
        "connected"               : (
            [0.0633, 0.0505, 0.0664, 0.0263, 0.0548, 0.0555],
            [0.0448, 0.053, 0.0583, 0.0411, 0.018, 0.0016]
        ),
        "extent_m"                : (
            [107.21, 69.2943, 26.3981, 11.8714, 11.3431, 9.5766],
            [110.0426, 65.8182, 19.7845, 21.8223, 11.4401, 7.4993]
        ),
        "group_speed_m_s"         : (
            [0.0272, 0.0127, 0.0435, 0.0376, 0.0311, 0.0219],
            [0.0001, 0.0001, 0.0, 0.0, 0.0, 0.0]
        ),
        "middle_aspect_ratio"     : (
            [1.5997, 1.456, 0.9317, 0.2681, 0.4366, 0.2171],
            [1.3399, 1.117, 0.6734, 0.3134, 0.1985, 0.1202]
        ),
        "polarization"            : (
            [0.0405, 0.0329, 0.0304, 0.0119, 0.0176, 0.0142],
            [0.0338, 0.0314, 0.0346, 0.0086, 0.0078, 0.004]
        ),
        "rearrangement_s"         : (
            [70.0689, 33.0474, 15.286, 3.8688, 0.982, 0.2914],
            [69.1022, 40.4378, 17.1828, 4.002, 1.2425, 0.3442]
        ),
        "spacing_m"               : (
            [17.9502, 5.2691, 1.5473, 0.5022, 0.2254, 0.218],
            [16.0339, 6.42, 1.3279, 0.6383, 0.2537, 0.2199]
        ),
        "speed_correlation_ratio" : (
            [0.0501, 0.0212, 0.0107, 0.0038, 0.006, 0.01],
            [0.011, 0.002, 0.0012, 0.0015, 0.0015, 0.0021]
        ),
        "wave_speed_m_s"          : (
            [1.2774, 1.8148, 1.3748, 4.4875, 3.6944, 3.1185],
            [1.5663, 0.4077, 2.3506, 3.4476, 3.9506, 3.2547]
        )
    }
    saved = (pytestconfig.rootpath / measured.STILL_AIR).read_text(encoding="utf-8")
    sweep = loads(saved)
    assert sweep["sizes"] == [10, 30, 100, 300, 1000, 3000]
    for name, (flock, fixed) in errors.items():
        flights  = sweep["statistics"][name]
        expected = fixed if name in {
            "aspect_ratio", "autocorrelation_s", "border_density",
            "middle_aspect_ratio", "speed_correlation_ratio", "wave_speed_m_s"
        } else [round(error * sqrt(10 / 9), 4) for error in fixed]
        assert [point["error"] for point in flights["fixed"]] == expected
        for flight, original in (("flocking", flock), ("fixed", fixed)):
            for point, error in zip(flights[flight], original, strict=True):
                point["error"] = error

    monkeypatch.chdir(tmp_path)
    archive = tmp_path / "still-air.json"
    archive.write_text(dumps(sweep, indent=2) + "\n", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["measure", str(archive)])
    load_task(".mise/tasks/docs/measure.py").main()

    assert measured.STILL_AIR.read_text(encoding="utf-8") == saved
    monkeypatch.setattr("sys.argv", ["measure", str(measured.STILL_AIR)])
    with raises(SystemExit, match="original still-air.json"):
        load_task(".mise/tasks/docs/measure.py").main()


@mark.parametrize(
    "tables",
    [
        param(("coupling_trial.nc",), id="trials"),
        param(("heading_trial.nc",), id="heading"),
        param(("noise_trial.nc",), id="uncharted"),
        param(("sweep.nc",), id="sweep"),
        param(("coupling_trial.nc", "sweep.nc"), id="both"),
        param((), id="neither")
    ]
)
def test_the_task_writes_what_the_run_named_saved_and_prints_where(
    capsys      : CaptureFixture[str],
    load_task   : Callable[[str], ModuleType],
    monkeypatch : MonkeyPatch,
    tables      : tuple[str, ...],
    tmp_path    : Path
):
    """
    Asserts that the task writes what `measured` and `swept` read from the
    run its first argument names into each chart file, creating its folder,
    for each table the run saved, and prints each file's path, exiting
    naming the run and writing nothing where it saved neither.
    """
    run = tmp_path / "runs" / "one"
    run.mkdir(parents=True)
    for table in tables:
        (run / table).touch()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["measure", "runs/one"])
    monkeypatch.setattr(measured, "measured", lambda run: {"trials": str(run)})
    monkeypatch.setattr(measured, "swept", lambda run: {"sweep": str(run)})

    with nullcontext() if tables else raises(
        SystemExit,
        match = "runs/one holds neither"
    ):
        load_task(".mise/tasks/docs/measure.py").main()

    written = {
        path: read
        for path, read, saving in (
            (
                measured.MEASURED,
                {"trials": "runs/one"},
                {"coupling_trial.nc", "heading_trial.nc", "noise_trial.nc"}
            ),
            (measured.STILL_AIR, {"sweep": "runs/one"}, {"sweep.nc"})
        )
        if saving & set(tables)
    }
    assert capsys.readouterr().out == "".join(f"{path}\n" for path in written)
    assert {path: loads(path.read_text()) for path in written} == written
    assert all(
        path.exists() == (path in written)
        for path in (measured.MEASURED, measured.STILL_AIR)
    )


def test_the_task_keeps_the_trial_the_run_did_not_fly(
    load_task   : Callable[[str], ModuleType],
    monkeypatch : MonkeyPatch,
    tmp_path    : Path
):
    """
    Asserts that the task lays the trial the run flew over the file already
    written, keeping the other trial's figures.
    """
    (tmp_path / "heading_trial.nc").touch()
    monkeypatch.chdir(tmp_path)
    measured.MEASURED.parent.mkdir(parents=True)
    measured.MEASURED.write_text(dumps({"coupling": {"kept": 1}, "heading": {}}))
    monkeypatch.setattr("sys.argv", ["measure", "."])
    monkeypatch.setattr(measured, "measured", lambda run: {"heading": {"flown": 2}})

    load_task(".mise/tasks/docs/measure.py").main()

    assert loads(measured.MEASURED.read_text()) == {
        "coupling" : {"kept": 1},
        "heading"  : {"flown": 2}
    }
