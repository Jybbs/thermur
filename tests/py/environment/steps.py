"""
Pins the fire data's steps, meaning the output the settings choose, read
again on every run, the air the graph lays out from it, and when a rerun
reads that air back from the cache.
"""

from common.declarations      import PACKAGED
from common.drones            import small
from common.runs              import computed
from contextlib               import nullcontext
from hamilton.caching.adapter import CachingBehavior
from numpy.testing            import assert_allclose, assert_array_equal
from pathlib import Path
from pytest  import fixture, mark

from thermur.environment.air   import Air
from thermur.environment.wrf   import WrfOutput
from thermur.pipeline.graph    import Graph
from thermur.pipeline.settings import Settings
from thermur.repo.checkout     import Checkout

pytestmark = mark.reads(*PACKAGED)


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


def test_the_quiet_air_step_lays_out_the_air_with_no_fire(
    clone    : Checkout,
    settings : Settings
):
    """
    Asserts that the `quiet_air` step lays out the air the output's winds
    blow through with no excess, on the grid the `air` step lays out.
    """
    computed   = graphed(clone, settings).compute("air", "quiet_air")
    air, quiet = computed["air"], computed["quiet_air"]

    assert isinstance(quiet, Air)
    assert (quiet.origin, quiet.spacing) == (air.origin, air.spacing)
    assert (quiet.channels[quiet.names.index("excess")] == 0).all()
