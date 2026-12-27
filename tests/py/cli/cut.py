"""
Pins the commands `thermur cut` runs, meaning that `thermur cut sample` cuts
the pinned sample from the output it is given under the default settings,
writes it into the clone the package was installed from, and prints the
file's path relative to it, and that `thermur cut held-out` does the same
for the held-out window cut from the output it is given, refusing any other
output.
"""

from netCDF4 import Dataset
from pathlib import Path
from pytest  import CaptureFixture, MonkeyPatch, fixture, mark, raises
from xarray  import open_dataset

from thermur.cli                 import app
from thermur.environment.schemas import Crop, Fires, Grid, ParametricThreat, Sample
from thermur.environment.wrf     import WrfOutput
from thermur.pipeline.settings   import Settings
from thermur.repo.checkout       import Checkout


@fixture
def output() -> WrfOutput:
    """
    Builds the small output a stand-in returns in place of the window a cut
    would read from a full simulation.
    """
    return WrfOutput.from_threat(
        ParametricThreat(
            grid = Grid(
                columns   = 20,
                levels    = 12,
                rows      = 3,
                snapshots = 3
            )
        ),
        crop = Crop(floor_m=20.0, levels=5, spacing_m=20.0)
    )


@mark.parametrize("simulation", Fires().windows)
def test_a_held_out_window_is_cut_into_the_clone_and_named_relative_to_it(
    capsys      : CaptureFixture[str],
    monkeypatch : MonkeyPatch,
    output      : WrfOutput,
    simulation  : str,
    tmp_path    : Path
):
    """
    Asserts that the command cuts the held-out window pinned for the output
    it is given under the default settings, writes it under the clone beside
    the sample, and prints the written file's path relative to the clone,
    the file carrying the license and naming the simulation it is cut from.
    """
    cuts: list[tuple[str, Sample, Settings]] = []
    window = Fires().windows[simulation]
    source = f"https://plumes.test/submitted_data/{simulation}"

    def cut(source: str, *, sample: Sample, settings: Settings) -> WrfOutput:
        """
        Records what a cut is given and stands in the small output for the
        one it would cut.
        """
        cuts.append((source, sample, settings))
        return output

    monkeypatch.setattr(Checkout, "installed", lambda: Checkout(root=tmp_path))
    monkeypatch.setattr(WrfOutput, "from_sample", cut)
    app(["cut", "held-out", source], result_action="return_value")

    assert cuts == [(source, window, Settings())]
    assert capsys.readouterr().out == f"data/samples/{window.file}\n"
    assert not (tmp_path / Sample().path).exists()

    with open_dataset(tmp_path / window.path, engine="netcdf4") as written:
        assert window.attributes.items() <= written.attrs.items()
        assert simulation in written.attrs["source"]


@mark.parametrize("simulation", [Sample().simulation, "wrfout_W5F7R3"])
def test_an_output_no_held_out_window_is_cut_from_writes_nothing(
    capsys      : CaptureFixture[str],
    monkeypatch : MonkeyPatch,
    simulation  : str,
    tmp_path    : Path
):
    """
    Asserts that the command refuses the sample's own output and an output
    no pick names, leaving no file written and nothing printed.
    """
    monkeypatch.setattr(Checkout, "installed", lambda: Checkout(root=tmp_path))

    with raises(ValueError, match=f"`{simulation}` is not an output a held-out"):
        app(["cut", "held-out", simulation], result_action="return_value")

    assert not (tmp_path / Sample().folder).exists()
    assert capsys.readouterr().out == ""


def test_a_window_missing_its_figures_writes_nothing_and_prints_nothing(
    capsys      : CaptureFixture[str],
    monkeypatch : MonkeyPatch,
    tmp_path    : Path
):
    """
    Asserts that the error a cut raises on a window missing its figures
    leaves the command with that error, no file written, and nothing
    printed.
    """

    def refused(source: str, *, sample: Sample, settings: Settings) -> WrfOutput:
        """
        Raises the error a cut raises on a window in which no cell burns.
        """
        raise ValueError("The window holds a snapshot in which no cell burns")

    monkeypatch.setattr(Checkout, "installed", lambda: Checkout(root=tmp_path))
    monkeypatch.setattr(WrfOutput, "from_sample", refused)

    with raises(ValueError, match="no cell burns"):
        app(["cut", "sample", "wrfout_W5F7R4"], result_action="return_value")

    assert not (tmp_path / Sample().folder).exists()
    assert capsys.readouterr().out == ""


def test_another_output_than_the_sample_s_writes_nothing_and_prints_nothing(
    capsys      : CaptureFixture[str],
    monkeypatch : MonkeyPatch,
    tmp_path    : Path
):
    """
    Asserts that the command refuses an output named other than the one the
    sample is cut from, leaving no file written and nothing printed.
    """
    monkeypatch.setattr(Checkout, "installed", lambda: Checkout(root=tmp_path))

    with raises(ValueError, match="`wrfout_W5F7R3` is not `wrfout_W5F7R4`"):
        app(["cut", "sample", "wrfout_W5F7R3"], result_action="return_value")

    assert not (tmp_path / Sample().folder).exists()
    assert capsys.readouterr().out == ""


def test_the_sample_is_cut_into_the_clone_and_named_relative_to_it(
    capsys      : CaptureFixture[str],
    monkeypatch : MonkeyPatch,
    output      : WrfOutput,
    tmp_path    : Path
):
    """
    Asserts that the command cuts the pinned sample from the output it
    is given under the default settings, writes it under the root of the
    clone `Checkout.installed` resolves, and prints the written file's path
    relative to that root, the file carrying the pinned sample's license
    and source.
    """
    cuts: list[tuple[str, Sample, Settings]] = []

    def cut(source: str, *, sample: Sample, settings: Settings) -> WrfOutput:
        """
        Records what a cut is given and stands in the small output for the
        one it would cut.
        """
        cuts.append((source, sample, settings))
        return output

    monkeypatch.setattr(Checkout, "installed", lambda: Checkout(root=tmp_path))
    monkeypatch.setattr(WrfOutput, "from_sample", cut)
    app(["cut", "sample", "wrfout_W5F7R4"], result_action="return_value")

    assert cuts == [("wrfout_W5F7R4", Sample(), Settings())]
    assert capsys.readouterr().out == "data/samples/wrf_sample.nc\n"

    with open_dataset(tmp_path / Sample().path, engine="netcdf4") as written:
        assert Sample().attributes.items() <= written.attrs.items()

    with Dataset(tmp_path / Sample().path) as written:
        assert written.data_model == Sample().format.replace("-", "").upper()
