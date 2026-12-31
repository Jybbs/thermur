"""
Pins the fire data's steps, meaning the output the settings choose, read
again on every run, the air the graph lays out from it, when a rerun reads
that air back from the cache, the fire a setting may be chosen on, and the
held-out windows opened from the clone.
"""

from common.declarations      import PACKAGED
from common.drones            import small
from common.runs              import computed
from contextlib               import nullcontext
from hamilton.caching.adapter import CachingBehavior
from hashlib       import sha256
from numpy.testing import assert_allclose, assert_array_equal
from pathlib       import Path
from pytest        import MonkeyPatch, fixture, mark, param, raises
from typing        import BinaryIO
from unittest.mock import create_autospec
from xarray        import Dataset

from thermur.environment         import steps
from thermur.environment.air     import Air
from thermur.environment.schemas import Fires, Sample
from thermur.environment.wrf     import WrfOutput
from thermur.pipeline.graph      import Graph
from thermur.pipeline.settings   import Settings
from thermur.repo.checkout       import Checkout

pytestmark = mark.reads(*PACKAGED)


@fixture
def installed(monkeypatch: MonkeyPatch, tmp_path: Path) -> Path:
    """
    Roots the clone the package reads as installed from at `tmp_path`.
    """
    monkeypatch.setattr(
        Checkout,
        "installed",
        classmethod(lambda _: Checkout(root=tmp_path))
    )
    return tmp_path


@fixture
def settings() -> Settings:
    """
    Builds the settings of the small flight `common.drones` declares.
    """
    return small()


def graphed(clone: Checkout, settings: Settings) -> Graph:
    """
    Builds a graph over the fire data's steps and the pipeline's, each graph
    a fresh run reading the cache the runs before it left in `clone`.
    """
    return Graph(
        checkout = clone,
        modules  = ("thermur.pipeline.steps", "thermur.environment.steps"),
        settings = settings
    )


@mark.usefixtures("installed")
@mark.parametrize("simulation", Fires().windows)
def test_a_held_out_window_is_refused_as_the_fire_a_setting_is_chosen_on(
    simulation: str
):
    """
    Asserts that the `chosen_fire` step refuses settings naming the file of
    a held-out window, so no step reading it chooses a setting there.
    """
    window = Fires().windows[simulation]

    with raises(ValueError, match=f"{window.file}` is held out, so no setting"):
        steps.chosen_fire("digest", Settings(simulation=window.path))


@mark.parametrize("simulation", Fires().windows)
def test_a_copy_of_a_held_out_window_in_the_clone_is_refused(
    installed  : Path,
    simulation : str
):
    """
    Asserts that the `chosen_fire` step reads the file the settings name
    under the clone the package was installed from, refusing one under a
    name no window carries that holds a held-out window's `source`.
    """
    copy = Path("data/outputs/copy.nc")
    (installed / copy).parent.mkdir(parents=True)
    Dataset(attrs=Fires().windows[simulation].attributes).to_netcdf(
        installed / copy,
        engine = "netcdf4"
    )

    with raises(ValueError, match=f"`{copy}` is held out.*cut from `{simulation}`"):
        steps.chosen_fire("digest", Settings(simulation=copy))


@mark.parametrize(
    "simulation",
    [
        param(None, id="threat"),
        param(Sample().path, id="sample")
    ]
)
def test_a_setting_may_be_chosen_on_the_threat_or_on_the_sample(
    installed   : Path,
    monkeypatch : MonkeyPatch,
    settings    : Settings,
    simulation  : Path | None
):
    """
    Asserts that a trial reads the threat or the verified sample, even if a
    warmer file takes the sample's place just after verification. The next
    run must refuse the replacement.
    """
    if simulation is not None:
        path = installed / simulation
        path.parent.mkdir(parents=True)
        data = settings.threat.dataset
        data.to_netcdf(path, engine="netcdf4")
        sample = Sample(digest=sha256(path.read_bytes()).hexdigest())
        verify = Sample.verify

        def swapped(self: Sample, file: BinaryIO):
            """
            Replaces the sample once its original bytes qualify.
            """
            verify(self, file)
            data.assign(T=data.T + 1).to_netcdf(path, engine="netcdf4")

        monkeypatch.setattr(Sample, "verify", swapped)
        monkeypatch.setattr(steps, "Fires", lambda: Fires(sample=sample))
        settings = settings.model_copy(update={"simulation": simulation})

    assert_array_equal(
        steps.chosen_fire("digest", settings).channels,
        WrfOutput.from_threat(settings.threat, crop=settings.crop).air.channels
    )
    if simulation is not None:
        with raises(ValueError, match="pinned"):
            steps.chosen_fire("digest", settings)


def test_a_second_run_reads_the_air_back_from_the_cache(
    clone    : Checkout,
    settings : Settings
):
    """
    Asserts that a second run of one set of settings opens the output again
    and reads back the `Air` the first run laid out, its channels and its
    grid as the first run left them.
    """
    first = graphed(clone, settings).compute("air")["air"]
    graph = graphed(clone, settings)

    second = graph.compute("air")["air"]

    assert computed(graph) == {"environment_digest", "wrf_output"}
    assert isinstance(second, Air)
    assert (second.names, second.origin, second.spacing) == (
        first.names, first.origin, first.spacing
    )
    assert_array_equal(second.channels, first.channels)


@mark.parametrize("held", [False, True], ids=["closed", "open"])
def test_an_output_changed_on_disk_lays_its_air_out_again(
    clone    : Checkout,
    held     : bool,
    settings : Settings,
    tmp_path : Path
):
    """
    Asserts that a run reads the air back from the cache while the file at
    the path the settings name holds the same values, and lays it out again
    once the file at that path holds other ones, even while a reader still
    has the original open.
    """
    path    = tmp_path / "wrfout.nc"
    dataset = settings.threat.dataset
    dataset.to_netcdf(path, engine="netcdf4")
    settings = settings.model_copy(update={"simulation": path})
    first    = graphed(clone, settings).compute("air")["air"]

    replacement = tmp_path / "next.nc"
    dataset.assign(T=dataset.T + 1).to_netcdf(replacement, engine="netcdf4")
    with WrfOutput.from_settings(settings).dataset if held else nullcontext():
        replacement.replace(path)
        changed = graphed(clone, settings)
        second  = changed.compute("air")["air"]

        unchanged = graphed(clone, settings)
        repeated  = unchanged.compute("air")["air"]

    assert "air" not in computed(unchanged)
    assert_array_equal(repeated.channels, second.channels)
    assert "air" in computed(changed)
    temperature = first.names.index("temperature")
    assert (second.channels[temperature] > first.channels[temperature]).all()


def test_each_held_out_window_is_opened_under_the_settings_crop(
    clone       : Checkout,
    monkeypatch : MonkeyPatch,
    settings    : Settings
):
    """
    Asserts that the `held_out_outputs` step opens the fetched file of each
    held-out window under the crop the settings hold, by the simulation the
    window is cut from, and opens them again on every run.
    """
    output = WrfOutput.from_settings(settings)
    monkeypatch.setattr(
        WrfOutput,
        "from_fetched",
        opened := create_autospec(WrfOutput.from_fetched, return_value=output)
    )
    graph = graphed(clone, settings)

    outputs = graph.compute("held_out_outputs")["held_out_outputs"]

    assert list(outputs) == list(Fires().windows)
    assert [(call.args, call.kwargs) for call in opened.call_args_list] == [
        ((window,), {"crop": settings.crop}) for window in Fires().windows.values()
    ]
    cache = graph.driver.cache
    assert (
        cache.behaviors[cache.last_run_id]["held_out_outputs"]
        is CachingBehavior.RECOMPUTE
    )


def test_the_fire_a_setting_is_chosen_on_is_read_again_on_every_run(
    clone    : Checkout,
    settings : Settings
):
    """
    Asserts that the `chosen_fire` step runs again on every run, so a file
    replaced under the path the settings name is read before a trial chooses
    a setting on it.
    """
    graph = graphed(clone, settings)
    graph.compute("chosen_fire")

    behaviors = graph.driver.cache.behaviors
    assert behaviors[graph.driver.cache.last_run_id]["chosen_fire"] is (
        CachingBehavior.RECOMPUTE
    )


def test_the_graph_lays_out_the_air_of_the_output_the_settings_choose(
    clone    : Checkout,
    settings : Settings
):
    """
    Asserts that the `air` step returns the air of the output the settings
    choose, here the threat's, and that the output it reads is opened again
    on every run.
    """
    graph = graphed(clone, settings)

    air      = graph.compute("air")["air"]
    expected = WrfOutput.from_settings(settings).air

    assert air.names == expected.names
    assert_allclose(air.channels, expected.channels)
    cache = graph.driver.cache
    assert cache.behaviors[cache.last_run_id]["wrf_output"] is CachingBehavior.RECOMPUTE
