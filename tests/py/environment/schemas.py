"""
Pins the records the fire data is read through:

- The heights a `Crop` lays out
- The points and sizes of the `Grid` a threat lays its dataset out on
- The dataset a `ParametricThreat` builds under WRF's names, and the reach
  its validator holds the front to
- The address, interval, and length of the `Sample`, the credit it gives,
  the request it sends, the fetch that checks and moves its file into place,
  and the checks it holds a window's figures to
- The `Conditions` a simulation's name carries, and the name `output_name`
  reads off a path or an address
- The sets `Fires` declares, the span it holds its held-out windows to, the
  pins and the reason each `Pick` carries, and the output it lets a setting
  be chosen on
- The docstring `documented` gives each field of a record
"""

from collections.abc     import Callable
from common.declarations import PACKAGED
from contextlib          import AbstractContextManager, nullcontext
from dataclasses         import fields
from equinox             import Module
from hashlib             import sha256
from importlib.metadata  import version
from numpy               import nan
from numpy.testing       import assert_allclose
from pathlib             import Path
from pydantic            import ValidationError
from pytest              import MonkeyPatch, mark, param, raises
from tempfile            import TemporaryDirectory
from unittest.mock       import Mock
from urllib.error        import URLError
from urllib.request      import Request, urlopen
from xarray              import Dataset

from thermur.environment.schemas import (
    BASE_K,
    Conditions,
    Crop,
    DRY_AIR_J_KG_K,
    Deposit,
    Fires,
    GRAVITY_M_S2,
    Grid,
    HEAT_CAPACITY_J_KG_K,
    License,
    ParametricThreat,
    Pick,
    REFERENCE_PA,
    Sample,
    documented,
    output_name
)
from thermur.repo.checkout import Checkout

pytestmark = mark.reads(*PACKAGED)


def measured(**figures: list[float]) -> Dataset:
    """
    Lays out the figures `WrfOutput.plume` measures over three snapshots
    15 s apart, each figure `figures` names replacing the one a developed
    plume holds.
    """
    plume = {
        "Time"        : [15.0, 30.0, 45.0],
        "burning_m2"  : [100.0, 200.0, 3000.0],
        "convected_k" : [1.0, 2.0, 1.5],
        "heated_k"    : [5.0, 6.0, 7.0],
        "hottest_k"   : [310.0, 312.04, 311.0]
    } | figures
    return Dataset(
        {name: ("Time", values) for name, values in plume.items() if name != "Time"},
        coords = {"Time": plume["Time"]}
    )


def picked(*simulations: str) -> tuple[Pick, ...]:
    """
    Builds one pick for each of `simulations`, each window written to a file
    named for its simulation.
    """
    return tuple(
        Pick(
            reason = f"A stand-in pick of {simulation}",
            window = Sample(file=Path(f"{simulation}.nc"), simulation=simulation)
        )
        for simulation in simulations
    )


def pinned() -> Sample:
    """
    Builds the sample pinning the figures `measured` lays out by default.
    """
    return Sample(
        burning_m2 = (100.0, 3000.0),
        hottest_k  = 312.0,
        times_s    = (15.0, 30.0, 45.0)
    )


def served(data: bytes, folder: Path, *, digest: str | None = None) -> Sample:
    """
    Writes `data` where the sample's address points once `folder` stands in
    for the bucket.

    Returns:
        The sample pinning `digest`, or the digest of `data` where none is
        given, with `folder` as its host.
    """
    sample = Sample(digest=digest or sha256(data).hexdigest(), host=folder.as_uri())
    (path := Path.from_uri(sample.address)).parent.mkdir(parents=True)
    path.write_bytes(data)
    return sample


def test_a_crop_lays_its_heights_out_evenly_from_its_floor():
    """
    Asserts that a crop's fixed heights start at its floor and step by its
    spacing, one per level, carried as the `height` coordinate.
    """
    heights = Crop(floor_m=10.0, levels=3, spacing_m=5.0).heights

    assert heights.dims == ("height",)
    assert heights.values.tolist() == [10.0, 15.0, 20.0]
    assert heights.height.values.tolist() == [10.0, 15.0, 20.0]


def test_a_fetch_downloads_into_a_temporary_file_beside_its_target(
    monkeypatch : MonkeyPatch,
    tmp_path    : Path
):
    """
    Asserts that a fetch writes its download into a temporary folder made
    in the folder the file lands in, so the move into place stays on one
    filesystem.
    """
    spy = Mock(wraps=TemporaryDirectory)
    monkeypatch.setattr("thermur.pipeline.files.TemporaryDirectory", spy)

    served(b"CDF", tmp_path / "bucket").fetch(tmp_path / "clone")

    spy.assert_called_once_with(dir=tmp_path / "clone/data/samples")


def test_a_fetch_moves_a_file_matching_its_digest_into_place(tmp_path: Path):
    """
    Asserts that a fetch downloads the file, moves it to the sample's path
    under the clone, leaves nothing else in its folder, and returns that
    path.
    """
    fetched = served(b"CDF", tmp_path / "bucket").fetch(tmp_path / "clone")

    assert fetched == tmp_path / "clone/data/samples/wrf_sample.nc"
    assert fetched.read_bytes() == b"CDF"
    assert list(fetched.parent.iterdir()) == [fetched]


def test_a_fetch_moves_nothing_from_a_file_with_another_digest(tmp_path: Path):
    """
    Asserts that a fetch whose file hashes to another digest than the pinned
    one raises naming both, leaving the folder empty.
    """
    sample = served(b"CDF", tmp_path / "bucket", digest="0" * 64)

    with raises(
        ValueError,
        match = (
            f"hashes to `{sha256(b'CDF').hexdigest()}` rather than the pinned "
            f"`{'0' * 64}`"
        )
    ):
        sample.fetch(tmp_path / "clone")

    assert list((tmp_path / "clone/data/samples").iterdir()) == []


def test_a_fetch_waits_on_its_download_for_at_most_its_timeout(
    monkeypatch : MonkeyPatch,
    tmp_path    : Path
):
    """
    Asserts that a fetch passes its timeout to the download, and that a
    download stalling past it raises `TimeoutError`, leaving the folder
    empty.
    """
    waits: list[float] = []

    def stalled(request: Request, *, timeout: float):
        """
        Records the timeout a download is given and raises as one stalling
        past it does.
        """
        waits.append(timeout)
        raise TimeoutError("timed out")

    monkeypatch.setattr("thermur.environment.schemas.urlopen", stalled)

    with raises(TimeoutError):
        Sample(timeout_s=5.0).fetch(tmp_path / "clone")

    assert waits == [5.0]
    assert list((tmp_path / "clone/data/samples").iterdir()) == []


def test_a_fetch_whose_download_fails_moves_nothing(tmp_path: Path):
    """
    Asserts that a fetch whose download fails raises the error the download
    raised, leaving the folder empty.
    """
    with raises(URLError):
        Sample(host=(tmp_path / "bucket").as_uri()).fetch(tmp_path / "clone")

    assert list((tmp_path / "clone/data/samples").iterdir()) == []


@mark.parametrize(
    ("path", "status"),
    [
        param(Sample().path, 0, id="the-fetched-output"),
        *(
            param(window.path, 0, id=f"the-fetched-{name}")
            for name, window in Fires().windows.items()
        ),
        param(Path("docs/pages/data/index.md"), 1, id="the-data-page"),
        param(Path(".mise/tasks/data/fetch"), 1, id="the-data-task")
    ]
)
def test_git_ignores_the_fetched_output_and_no_other_data_folder(
    checkout : Checkout,
    path     : Path,
    status   : int
):
    """
    Asserts that git ignores the file a fetch writes under the clone's
    `data/` folder, and no file under a `data` folder deeper in the clone.
    """
    assert checkout.run("git", "check-ignore", path, check=False).returncode == status


def test_a_grid_places_each_point_from_its_spacings():
    """
    Asserts that a grid's mass points sit midway between its staggered ones,
    its staggered levels start at the ground, and its snapshots start at
    zero, each along the WRF dimension it lies on, and that its extent runs
    to its last staggered column, row, and level.
    """
    grid = Grid(
        columns    = 3,
        interval_s = 10.0,
        level_m    = 4.0,
        levels     = 2,
        rows       = 5,
        snapshots  = 3,
        spacing_m  = 2.0
    )

    assert (
        grid.centers.dims,
        grid.centers.values.tolist()
    ) == (("west_east",), [1.0, 3.0, 5.0])
    assert (grid.depths.dims, grid.depths.values.tolist()) == (
        ("bottom_top_stag",),
        [0.0, 4.0, 8.0]
    )
    assert (
        grid.heights.dims,
        grid.heights.values.tolist()
    ) == (("bottom_top",), [2.0, 6.0])
    assert (
        grid.seconds.dims,
        grid.seconds.values.tolist()
    ) == (("Time",), [0.0, 10.0, 20.0])
    assert (grid.length_m, grid.span_s) == (6.0, 20.0)
    assert grid.extent_m == (6.0, 10.0, 8.0)


def test_a_grid_sizes_each_staggered_dimension_one_past_its_mass_points():
    """
    Asserts that a grid sizes every dimension WRF names, each staggered
    one holding one point more than the mass points it bounds, and lays its
    zeros out over the dimensions named in their order.
    """
    grid = Grid(
        columns   = 4,
        levels    = 3,
        rows      = 2,
        snapshots = 5
    )

    assert grid.sizes == {
        "Time"             : 5,
        "bottom_top"       : 3,
        "bottom_top_stag"  : 4,
        "south_north"      : 2,
        "south_north_stag" : 3,
        "west_east"        : 4,
        "west_east_stag"   : 5
    }
    assert grid.zeros("west_east_stag", "Time").shape == (5, 5)


@mark.parametrize(
    ("sample", "address"),
    [
        param(
            Sample(),
            "https://data.thermur.fyi/samples/"
            "6e9eed4b67be50f4fe4509b198f30df85261c2347e5ca3c27f117dd5d22c82df/"
            "wrf_sample.nc",
            id = "the-pinned-sample"
        ),
        param(
            Sample(digest="a" * 64, host="https://bucket.test"),
            f"https://bucket.test/samples/{'a' * 64}/wrf_sample.nc",
            id = "another-digest-on-another-host"
        )
    ]
)
def test_a_sample_addresses_its_file_under_a_key_carrying_its_digest(
    address : str,
    sample  : Sample
):
    """
    Asserts that the sample's address names its host and then the key the
    file is published under, `samples/`, the digest, and the file, so each
    digest takes an address of its own.
    """
    assert sample.address == address


def test_a_sample_attributes_its_file_to_the_dataset_it_is_cut_from():
    """
    Asserts that the attributes a written sample carries name its license
    and, as its source, the simulation and the credit of the dataset the
    sample holds, crediting no creator the dataset does not name.
    """
    assert Sample(
        dataset = Deposit(
            creators = ("Ada Author", "Bo de Brie"),
            doi      = "10.0000/test",
            title    = "Test Dataset"
        ),
        license    = License(address="https://license.test", name="CC0 1.0"),
        simulation = "wrfout_W3F1R0"
    ).attributes == {
        "license" : "CC0 1.0, https://license.test",
        "source"  : (
            "Cut from wrfout_W3F1R0 of the Test Dataset by Ada Author and "
            "Bo de Brie, https://doi.org/10.0000/test"
        )
    }


def test_a_sample_measures_its_interval_between_its_snapshots():
    """
    Asserts that a sample's interval is the one gap its snapshots stand at.
    """
    assert Sample(times_s=(0.0, 30.0, 60.0)).interval_s == 30.0


@mark.parametrize(
    ("message", "times_s"),
    [
        param("not enough values to unpack", (0.0,), id="a-lone-snapshot"),
        param("too many values to unpack", (0.0, 30.0, 45.0), id="two-gaps")
    ]
)
def test_a_sample_refuses_snapshots_at_no_one_gap(
    message : str,
    times_s : tuple[float, ...]
):
    """
    Asserts that a sample whose snapshots stand at no gap, or at more than
    one, has no interval.
    """
    with raises(ValueError, match=message):
        _ = Sample(times_s=times_s).interval_s


@mark.parametrize(
    ("creators", "surnames"),
    [
        param(
            ("Nadya Moisseeva", "Roland Stull"),
            ("Moisseeva", "Stull"),
            id = "the-record-s"
        ),
        param(("Plato",), ("Plato",), id="a-lone-name"),
        param(("Bo de Brie",), ("Brie",), id="a-particle-left-off")
    ]
)
def test_a_deposit_reads_the_last_word_of_each_creator_s_name(
    creators : tuple[str, ...],
    surnames : tuple[str, ...]
):
    """
    Asserts that a deposit's surnames are the last word of each creator's
    name, a lone name kept whole and a particle before the last word left
    off.
    """
    assert Deposit(creators=creators).surnames == surnames


def test_a_sample_measures_its_length_across_its_rectangle():
    """
    Asserts that a sample's length is the east edge of its rectangle less
    its west edge.
    """
    assert Sample(x_m=(1000.0, 4000.0)).length_m == 3000.0


@mark.parametrize(
    ("columns", "speed_m_s", "held"),
    [
        param(50, 7.8, nullcontext(), id="reaching-the-column-of-an-even-count"),
        param(
            50,
            7.81,
            raises(ValidationError, match="reaches 981 m .* domain 2000 m long"),
            id = "passing-the-column-of-an-even-count"
        ),
        param(51, 8.2, nullcontext(), id="reaching-the-column-of-an-odd-count"),
        param(
            51,
            8.21,
            raises(ValidationError, match="reaches 1021 m .* domain 2040 m long"),
            id = "passing-the-column-of-an-odd-count"
        )
    ]
)
def test_a_threat_holds_its_front_short_of_the_column_a_median_reads(
    columns   : int,
    speed_m_s : float,
    held      : AbstractContextManager[object]
):
    """
    Asserts that a threat whose front and five times its `edge_m` ahead
    of it reach the center of the first column a median reads by the last
    snapshot validates, and one passing it is refused, on a domain the front
    crosses for 100 s behind an edge of 40 m, that column being the western
    of the two middle columns of an even count.
    """
    with held:
        ParametricThreat(
            grid = Grid(
                columns    = columns,
                interval_s = 10.0,
                snapshots  = 11,
                spacing_m  = 40.0
            ),
            speed_m_s = speed_m_s
        )


@mark.parametrize(
    ("record", "field", "value"),
    [
        param(Crop, "floor_m", 0.0, id="crop-floor"),
        param(Crop, "levels", 0, id="crop-levels"),
        param(Crop, "spacing_m", 0.0, id="crop-spacing"),
        param(Grid, "columns", 0, id="grid-columns"),
        param(Grid, "interval_s", 0.0, id="grid-interval"),
        param(Grid, "level_m", 0.0, id="grid-level-depth"),
        param(Grid, "levels", 0, id="grid-levels"),
        param(Grid, "rows", 0, id="grid-rows"),
        param(Grid, "snapshots", 0, id="grid-snapshots"),
        param(Grid, "spacing_m", 0.0, id="grid-spacing"),
        param(ParametricThreat, "anomaly_k", 0.0, id="threat-anomaly"),
        param(ParametricThreat, "edge_m", 0.0, id="threat-edge"),
        param(ParametricThreat, "speed_m_s", -1.0, id="threat-speed"),
        param(Sample, "timeout_s", 0.0, id="sample-timeout")
    ]
)
def test_a_record_refuses_a_value_past_a_field_s_bound(
    field  : str,
    record : type[Crop | Grid | ParametricThreat | Sample],
    value  : float
):
    """
    Asserts that each bounded field of the fire data's records refuses the
    first value past its bound, naming the field.
    """
    with raises(ValidationError, match=field):
        record(**{field: value})


def test_a_sample_refuses_a_window_naming_every_figure_it_misses():
    """
    Asserts that a window missing several figures is refused once, naming
    each of them.
    """
    with raises(ValueError, match="no cell burns, and burns 0 and 3,000 m²"):
        pinned().check(measured(burning_m2=[0.0, 200.0, 3000.0]), duration_s=30.0)


def test_a_sample_refuses_a_window_with_no_snapshots():
    """
    Asserts that a window with no snapshots fails before its extrema are
    read.
    """
    with raises(ValueError, match="holds no snapshots"):
        pinned().check(measured().isel(Time=slice(0)), duration_s=30.0)


@mark.parametrize(
    "field",
    [
        param({"digest": "6f97"}, id="a-short-digest"),
        param({"digest": "E" * 64}, id="an-uppercase-digest"),
        param({"window_digest": "6f97"}, id="a-short-window-digest")
    ]
)
def test_a_sample_refuses_a_pin_outside_its_form(field: dict[str, str]):
    """
    Asserts that a digest other than 64 lowercase hexadecimal digits is
    refused.
    """
    with raises(ValidationError):
        Sample(**field)


def test_a_sample_requests_its_file_naming_the_package_alone():
    """
    Asserts that the request for the file goes to the sample's address
    and names the package and its installed version as the client, the one
    header it sends.
    """
    request = Sample().request

    assert request.full_url == Sample().address
    assert request.header_items() == [("User-agent", f"thermur/{version('thermur')}")]


def test_a_sample_takes_a_window_holding_its_figures():
    """
    Asserts that a window falling at the pinned times, burning the pinned
    areas, and reaching the pinned hottest air to a tenth of a kelvin,
    with the air above the fire warmer than the ambient convection in every
    snapshot, passes the check.
    """
    pinned().check(measured(), duration_s=30.0)


def test_a_sample_takes_a_window_where_smoke_fills_the_last_snapshot():
    """
    Asserts that the ambient convection can be measured where clear air
    remains in earlier snapshots alone.
    """
    pinned().check(measured(convected_k=[1.0, 2.0, nan]), duration_s=30.0)


def test_a_second_fetch_replaces_the_file_afresh(tmp_path: Path):
    """
    Asserts that fetching again over an earlier fetch replaces the file, so
    a file edited since reads as the bucket serves it.
    """
    sample = served(b"CDF", tmp_path / "bucket")
    sample.fetch(tmp_path / "clone").write_bytes(b"edited")

    assert sample.fetch(tmp_path / "clone").read_bytes() == b"CDF"


def test_a_set_spanning_what_it_is_picked_for_is_taken():
    """
    Asserts that a set reaching both ends of the winds over two soundings
    and two fireline lengths is taken, from the fewest windows that span
    them.
    """
    fires = Fires(held_out=picked("wrfout_W3F7R0", "wrfout_W12F7R4L4"))

    assert list(fires.windows) == ["wrfout_W3F7R0", "wrfout_W12F7R4L4"]


def test_a_still_threat_burns_nothing():
    """
    Asserts that a front advancing at no speed validates, leaving every cell
    of every snapshot unburned.
    """
    assert ParametricThreat(speed_m_s=0.0).dataset.GRNHFX.max() == 0


def test_a_threat_burns_a_cell_the_moment_its_front_reaches_the_center():
    """
    Asserts that a threat's ground heat flux shows a cell burning at the
    snapshot its front reaches the cell's center, and the next cell not yet.
    """
    threat  = ParametricThreat(speed_m_s=11.5, grid=Grid(interval_s=10.0, snapshots=13))
    burning = threat.dataset.GRNHFX.isel(Time=-1, south_north=0).values

    assert (burning[34], burning[35]) == (1.0, 0.0)


def test_a_threat_lays_its_front_out_under_wrf_s_names():
    """
    Asserts that the threat's dataset holds each variable a WRF-SFIRE output
    holds that the fire data reads, on the dimensions WRF writes it on and
    in single precision, with the grid's spacing as its `DX` and `DY`.
    """
    dataset = ParametricThreat().dataset

    assert {name: variable.dims for name, variable in dataset.data_vars.items()} == {
        "GRNHFX" : ("Time", "south_north", "west_east"),
        "P"      : ("Time", "bottom_top", "south_north", "west_east"),
        "PB"     : ("Time", "bottom_top", "south_north", "west_east"),
        "PH"     : ("Time", "bottom_top_stag", "south_north", "west_east"),
        "PHB"    : ("Time", "bottom_top_stag", "south_north", "west_east"),
        "T"      : ("Time", "bottom_top", "south_north", "west_east"),
        "U"      : ("Time", "bottom_top", "south_north", "west_east_stag"),
        "V"      : ("Time", "bottom_top", "south_north_stag", "west_east"),
        "W"      : ("Time", "bottom_top_stag", "south_north", "west_east"),
        "XTIME"  : ("Time",),
        "tr17_1" : ("Time", "bottom_top", "south_north", "west_east")
    }
    assert {dataset[name].dtype.name for name in dataset.data_vars} == {"float32"}
    assert dataset.attrs == {"DX": 40.0, "DY": 40.0}


@mark.parametrize(
    ("figures", "duration_s", "message"),
    [
        param(
            {"Time": [15.0, 30.0, 60.0]},
            30.0,
            r"falls at \[15.0, 30.0, 60.0\] s rather than at \[15.0, 30.0, 45.0\] s",
            id = "at-other-times"
        ),
        param(
            {},
            60.0,
            "spans 30 s, short of 60 s",
            id = "too-short"
        ),
        param(
            {"burning_m2": [100.0, 0.0, 3000.0]},
            30.0,
            "holds a snapshot in which no cell burns",
            id = "burning-out"
        ),
        param(
            {"burning_m2": [100.0, 200.0, 4000.0]},
            30.0,
            "burns 100 and 4,000 m² rather than the pinned 100 and 3,000 m²",
            id = "burning-another-area"
        ),
        param(
            {"heated_k": [5.0, nan, 7.0]},
            30.0,
            "missing or nonfinite",
            id = "missing-heat-above-the-fire"
        ),
        param(
            {"burning_m2": [100.0, -1.0, 3000.0]},
            30.0,
            "holds a snapshot in which no cell burns",
            id = "negative-burning-area"
        ),
        param(
            {"heated_k": [5.0, 2.0, 7.0]},
            30.0,
            "exceeds the ambient profile by no more than the 2.0 K",
            id = "matched-by-the-convection"
        ),
        param(
            {"convected_k": [1.0, 2.0, -float("inf")]},
            30.0,
            "missing or nonfinite",
            id = "nonfinite-ambient-convection"
        ),
        param(
            {"convected_k": [nan, nan, nan]},
            30.0,
            "holds no air the smoke has not reached",
            id = "with-no-ambient-air"
        ),
        param(
            {"hottest_k": [310.0, 312.05, 311.0]},
            30.0,
            "reaches 312.1 K rather than the pinned 312 K",
            id = "reaching-other-air"
        )
    ]
)
def test_a_sample_refuses_a_window_missing_a_figure_naming_it(
    duration_s : float,
    figures    : dict[str, list[float]],
    message    : str
):
    """
    Asserts that a window missing any one figure the sample holds it to is
    refused with a message naming that figure.
    """
    with raises(ValueError, match=message):
        pinned().check(measured(**figures), duration_s=duration_s)


def test_a_threat_s_base_state_cools_at_the_dry_adiabatic_rate():
    """
    Asserts that the threat's base-state pressure is the one at which air
    holding `BASE_K` of potential temperature cools by `g / c_p` per meter,
    and that its base-state geopotential is `g` times each staggered level's
    depth.
    """
    threat  = ParametricThreat()
    dataset = threat.dataset.isel(Time=0, south_north=0, west_east=0)

    assert_allclose(
        BASE_K * (dataset.PB / REFERENCE_PA) ** (DRY_AIR_J_KG_K / HEAT_CAPACITY_J_KG_K),
        BASE_K - GRAVITY_M_S2 * threat.grid.heights.values / HEAT_CAPACITY_J_KG_K,
        rtol = 1e-6
    )
    assert_allclose(
        dataset.PHB.values,
        GRAVITY_M_S2 * threat.grid.depths.values,
        rtol = 1e-6
    )


@mark.network
def test_the_bucket_serves_the_pinned_file_at_its_address():
    """
    Asserts that the bucket answers the request for the file at the sample's
    address with the file's pinned size, read from the response's headers
    rather than from the file, whose digest the fetch checks.
    """
    request        = Sample().request
    request.method = "HEAD"

    with urlopen(request, timeout=Sample().timeout_s) as response:
        assert response.status == 200
        assert int(response.headers["Content-Length"]) == 81215582


def test_a_threat_warms_and_burns_behind_its_front_alone():
    """
    Asserts that the threat's perturbation potential temperature reaches its
    anomaly far behind the front and nothing far ahead of it, as its smoke
    tracer reaches one and nothing, and that the ground burns on each cell
    whose center the front has reached and on no other.
    """
    threat  = ParametricThreat(anomaly_k=10.0, edge_m=1.0, speed_m_s=10.0)
    dataset = threat.dataset.isel(Time=-1, bottom_top=0, south_north=0)
    front   = threat.speed_m_s * threat.grid.span_s
    centers = threat.grid.centers.values

    assert_allclose(dataset.T.values[centers < front - 40], 10.0)
    assert_allclose(dataset.T.values[centers > front + 40], 0.0, atol=1e-6)
    assert_allclose(dataset.tr17_1.values[centers < front - 40], 1.0)
    assert (dataset.GRNHFX.values == (centers <= front)).all()
    assert threat.dataset.XTIME.values.tolist() == [
        seconds / 60 for seconds in threat.grid.seconds.values.tolist()
    ]


@mark.parametrize(
    ("simulation", "conditions"),
    [
        param(
            Sample().simulation,
            Conditions(fuel=7, sounding="R4", wind_m_s=5.0),
            id = "the-sample-at-the-standard-fireline"
        ),
        param(
            "wrfout_W4F7R4L1",
            Conditions(
                fireline_km = 1.0,
                fuel        = 7,
                sounding    = "R4",
                wind_m_s    = 4.0
            ),
            id = "a-shorter-fireline"
        ),
        param(
            "wrfout_W12F13R0",
            Conditions(fuel=13, sounding="R0", wind_m_s=12.0),
            id = "two-digits-of-wind-and-of-fuel"
        ),
        param(
            "wrfout_W3F7R7T",
            Conditions(fuel=7, sounding="R7", wind_m_s=3.0),
            id = "a-tall-domain"
        ),
        param(
            "wrfout_W3F7R5TE",
            Conditions(fuel=7, sounding="R5", wind_m_s=3.0),
            id = "a-tall-domain-run-longer"
        )
    ]
)
def test_a_simulation_s_name_carries_the_conditions_it_was_run_under(
    conditions : Conditions,
    simulation : str
):
    """
    Asserts that the wind, the fuel, the sounding, and the fireline length
    are read from an output's name as the dataset's README sets them out, a
    name carrying no `L` standing for the standard 2 km, and that a sample
    reads its own conditions from its simulation.
    """
    assert Conditions.from_name(simulation) == conditions
    assert Sample(simulation=simulation).conditions == conditions
    assert (conditions.fireline_km == 2.0) == ("L" not in simulation)


@mark.parametrize(
    "simulation",
    [
        param("wrf_sample.nc", id="a-cut-file"),
        param("wrfout_W5F7", id="no-sounding"),
        param("wrfout_W5F7R4X", id="an-unknown-suffix"),
        param("prefix_wrfout_W5F7R4", id="a-leading-word")
    ]
)
def test_a_name_outside_the_dataset_s_naming_carries_no_conditions(simulation: str):
    """
    Asserts that a name the dataset's naming does not produce is refused,
    naming it.
    """
    with raises(ValueError, match=f"`{simulation}` does not name an output"):
        Conditions.from_name(simulation)


@mark.parametrize(
    "simulation",
    [
        param("wrfout_W5F0R4", id="below-the-first-category"),
        param("wrfout_W5F14R4", id="past-the-last-category")
    ]
)
def test_a_fuel_outside_anderson_s_categories_is_refused(simulation: str):
    """
    Asserts that a name setting a fuel outside the Anderson categories 1
    to 13 is refused, where category 13 itself is read, as the case reading
    `wrfout_W12F13R0` pins.
    """
    with raises(ValidationError, match="fuel"):
        Conditions.from_name(simulation)


@mark.parametrize(
    ("source", "name"),
    [
        param("wrfout_W5F7R4", "wrfout_W5F7R4", id="a-bare-name"),
        param("/data/full/wrfout_W3F7R4", "wrfout_W3F7R4", id="a-path"),
        param(
            "https://dataset.test/published/wrfout_W12F7R4?download=1",
            "wrfout_W12F7R4",
            id = "an-address-carrying-a-query"
        ),
        param("http://dataset.test/wrfout_W4F7R4L1", "wrfout_W4F7R4L1", id="plain-http")
    ]
)
def test_an_output_is_named_by_the_last_part_of_its_path_or_address(
    name   : str,
    source : str
):
    """
    Asserts that the name of an output is the last part of a path, or of the
    path of an HTTP or HTTPS address, leaving out the address's query.
    """
    assert output_name(source) == name


def test_documented_sets_each_field_s_doc_to_its_docstring_unindented():
    """
    Asserts that each field of a documented record carries the docstring
    beneath it with its indentation and its surrounding newlines removed,
    and a field carrying none keeps no doc.
    """

    @documented
    class Spring(Module):
        """
        A stand-in record.
        """

        length_m: float = 1.0
        """
        The rest length, in meters, across
        two lines.
        """

        stiffness: float = 1.0

    assert {declared.name: declared.doc for declared in fields(Spring)} == {
        "length_m"  : "The rest length, in meters, across\ntwo lines.",
        "stiffness" : None
    }


@mark.parametrize(
    "simulation",
    [
        param(None, id="the-parametric-threat"),
        param(Sample().path, id="the-sample"),
        param(Path("data/outputs/wrfout_other.nc"), id="an-output-of-the-reader-s-own")
    ]
)
def test_a_setting_may_be_chosen_on_the_threat_and_on_the_sample(
    simulation : Path | None,
    tmp_path   : Path
):
    """
    Asserts that the parametric threat, which no file holds, passes with no
    bytes to read, and that the sample passes under its own name or another,
    handing back the bytes its digest was checked over.
    """
    if simulation is not None:
        (tmp_path / simulation).parent.mkdir(parents=True)
        Dataset(attrs=Sample().attributes).to_netcdf(
            tmp_path / simulation,
            engine = "netcdf4"
        )

    contents = (tmp_path / simulation).read_bytes() if simulation else None
    sample   = Sample(digest=sha256(contents).hexdigest()) if contents else Sample()
    assert Fires(sample=sample).chosen(simulation, root=tmp_path) == contents


@mark.parametrize(
    "name",
    [
        param(Path("other.nc"), id="a-neutral-name"),
        param(Sample().file, id="the-sample-s-name")
    ]
)
def test_a_reencoded_window_cannot_pass_as_the_sample(name: Path, tmp_path: Path):
    """
    Asserts that a held-out window rewritten under another encoding with its
    attribution removed, which no name, `source`, or digest marks as held
    out, is still refused, since its digest is not the sample's.
    """
    data = Dataset({"GRNHFX": ("Time", [0.0, 1.0])})
    data.assign_attrs(source=next(iter(Fires().windows))).to_netcdf(
        original := tmp_path / "window.nc",
        engine = "netcdf4"
    )
    data.to_netcdf(
        tmp_path / name,
        encoding = {"GRNHFX": {"zlib": True}},
        engine   = "netcdf4"
    )
    window = next(iter(Fires().windows.values())).model_copy(
        update = {"digest": sha256(original.read_bytes()).hexdigest()}
    )
    fires = Fires().model_copy(
        update = {"held_out": (Pick(reason="A copy", window=window),)}
    )

    assert original.read_bytes() != (tmp_path / name).read_bytes()
    with raises(ValueError, match=window.simulation):
        fires.chosen(original, root=tmp_path)
    with raises(ValueError, match="pinned"):
        fires.chosen(name, root=tmp_path)


@mark.parametrize("name", list(Fires().windows))
@mark.parametrize(
    "spelled",
    [
        param(str, id="as-pinned"),
        param(str.lower, id="in-lowercase"),
        param(str.upper, id="in-uppercase")
    ]
)
@mark.parametrize(
    "folder",
    [
        param(Sample().folder, id="in-the-clone"),
        param(Path("/elsewhere/copies"), id="in-another-folder")
    ]
)
def test_no_setting_is_chosen_on_a_held_out_window(
    folder   : Path,
    name     : str,
    spelled  : Callable[[str], str],
    tmp_path : Path
):
    """
    Asserts that the file of each held-out window is refused as a fire a
    setting may be chosen on, wherever it sits and in any case, naming the
    file, the simulation it is cut from, and the sample to choose on in
    its place.
    """
    path = folder / spelled(Fires().windows[name].file.name)

    with raises(
        ValueError,
        match = f"`{path}` is held out.*cut from `{name}`.*`{Sample().path}`"
    ):
        Fires().chosen(path, root=tmp_path)


@mark.parametrize("name", list(Fires().windows))
def test_a_renamed_copy_of_a_held_out_window_is_refused(name: str, tmp_path: Path):
    """
    Asserts that a file under a name no window carries is refused as a fire
    a setting may be chosen on where its bytes hash to the digest pinned
    for a held-out window, as a renamed copy or a link to that window's file
    does, naming the simulation the window is cut from.
    """
    path = tmp_path / "data/outputs/renamed.nc"
    path.parent.mkdir(parents=True)
    Dataset().to_netcdf(path, engine="netcdf4")
    fires  = Fires()
    copied = fires.windows[name].model_copy(
        update = {"digest": sha256(path.read_bytes()).hexdigest()}
    )

    with raises(ValueError, match=f"held out.*cut from `{name}`"):
        fires.model_copy(
            update = {"held_out": (Pick(reason="A copy", window=copied),)}
        ).chosen(path.relative_to(tmp_path), root=tmp_path)


@mark.parametrize("name", list(Fires().windows))
@mark.parametrize(
    "attributed",
    [
        param(lambda window: window.attributes["source"], id="as-a-cut-writes-it"),
        param(
            lambda window: f"{window.attributes['source']}.",
            id = "with-a-period-appended"
        ),
        param(lambda window: window.attributes["source"].upper(), id="in-uppercase"),
        param(lambda window: window.simulation, id="as-the-simulation-alone"),
        param(
            lambda window: ["Rewritten by hand", window.simulation],
            id = "as-one-of-several-strings"
        ),
        param(
            lambda window: [*window.simulation.partition("_")],
            id = "split-about-its-underscore"
        ),
        param(
            lambda window: [
                f"Cut from {window.simulation[:-2]}",
                window.simulation[-2:]
            ],
            id = "split-before-its-last-two-characters"
        ),
        param(
            lambda window: [
                "Cut from", "wrfout_",
                window.simulation.removeprefix("wrfout_")
            ],
            id = "split-after-a-string-of-attribution"
        ),
        param(
            lambda window: [
                "Cut from wrfout_",
                window.simulation.removeprefix("wrfout_"),
                "of the dataset"
            ],
            id = "split-between-strings-of-attribution"
        )
    ]
)
def test_a_file_carrying_a_held_out_window_s_source_is_refused(
    attributed : Callable[[Sample], str | list[str]],
    name       : str,
    tmp_path   : Path
):
    """
    Asserts that a file under a name no window carries, whose bytes match no
    pinned digest, is refused as a fire a setting may be chosen on where its
    `source` attribute names the simulation a held-out window is cut from,
    however that attribute is cased, punctuated, or split into strings,
    naming that simulation.
    """
    path = tmp_path / "data/outputs/rewritten.nc"
    path.parent.mkdir(parents=True)
    Dataset(attrs={"source": attributed(Fires().windows[name])}).to_netcdf(
        path,
        engine = "netcdf4"
    )

    with raises(ValueError, match=f"held out.*cut from `{name}`"):
        Fires().chosen(path.relative_to(tmp_path), root=tmp_path)


@mark.parametrize("name", list(Fires().windows))
@mark.parametrize(
    "attributed",
    [
        param(
            lambda _: [Sample().attributes["source"], "Rewritten by hand"],
            id = "several-strings-naming-the-sample"
        ),
        param(
            lambda window: f"Cut from {window.simulation}E",
            id = "a-simulation-whose-name-extends-a-held-out-one"
        ),
        param(
            lambda window: [
                f"Cut from {window.simulation[:-2]}",
                f"{window.simulation[-2:]}E"
            ],
            id = "a-simulation-extending-a-held-out-one-split-across-strings"
        ),
        param(
            lambda window: [
                "Cut from", "wrfout_",
                f"{window.simulation.removeprefix('wrfout_')}E",
                "of the dataset"
            ],
            id = "a-simulation-extending-a-held-out-one-beside-attribution"
        )
    ]
)
def test_a_file_whose_source_names_no_held_out_simulation_may_be_chosen_on(
    attributed : Callable[[Sample], str | list[str]],
    name       : str,
    tmp_path   : Path
):
    """
    Asserts that a file whose `source` attribute names no held-out window's
    simulation as a whole name passes as a fire a setting may be chosen on,
    whether that attribute holds several strings or names a simulation whose
    name only begins with a held-out one's.
    """
    simulation = Path("data/outputs/other.nc")
    (tmp_path / simulation).parent.mkdir(parents=True)
    Dataset(attrs={"source": attributed(Fires().windows[name])}).to_netcdf(
        tmp_path / simulation,
        engine = "netcdf4"
    )

    contents = (tmp_path / simulation).read_bytes()
    sample   = Sample(digest=sha256(contents).hexdigest())
    assert Fires().holding(contents) == []
    assert Fires(sample=sample).chosen(simulation, root=tmp_path) == contents


@mark.parametrize("name", list(Fires().windows))
@mark.parametrize("suffix", [param("", id="bare"), param(".nc", id="as-netcdf")])
def test_an_output_named_for_a_held_out_simulation_is_refused(
    name     : str,
    suffix   : str,
    tmp_path : Path
):
    """
    Asserts that a file named for the simulation a held-out window is cut
    from, as that simulation's whole output is, is refused as a fire a
    setting may be chosen on before anything is read from it.
    """
    with raises(ValueError, match=f"held out.*cut from `{name}`"):
        Fires().chosen(Path(f"data/outputs/{name}{suffix}"), root=tmp_path)


@mark.parametrize("name", list(Fires().windows))
@mark.parametrize(
    "target",
    [
        param(lambda window: window.simulation, id="the-simulation"),
        param(lambda window: f"{window.simulation}.nc", id="the-simulation-as-netcdf"),
        param(lambda window: window.file.name, id="the-window-s-file")
    ]
)
def test_a_link_to_an_output_named_for_a_held_out_window_is_refused(
    name     : str,
    target   : Callable[[Sample], str],
    tmp_path : Path
):
    """
    Asserts that a link under a name no window carries is refused as a fire
    a setting may be chosen on where the file it resolves to is named for a
    held-out window, though that file carries no `source` attribute and its
    bytes match no pinned digest.
    """
    resolved = tmp_path / "elsewhere" / target(Fires().windows[name])
    resolved.parent.mkdir()
    Dataset().to_netcdf(resolved, engine="netcdf4")
    link = Path("data/outputs/renamed.nc")
    (tmp_path / link).parent.mkdir(parents=True)
    (tmp_path / link).symlink_to(resolved)

    with raises(ValueError, match=f"held out.*cut from `{name}`"):
        Fires().chosen(link, root=tmp_path)


@mark.parametrize("name", list(Fires().windows))
def test_each_held_out_window_carries_pins_of_its_own_and_a_reason(name: str):
    """
    Asserts that each held-out window sets the simulation, the file, the two
    digests, the burning areas, and the hottest air it is pinned to, each
    digest differing from the sample's, keeps the sample's snapshots and
    columns, and sits in a pick giving its reason as one sentence with no
    closing period.
    """
    fires   = Fires()
    window  = fires.windows[name]
    (pick,) = [pick for pick in fires.held_out if pick.window is window]

    assert {
        "burning_m2", "digest", "file", "hottest_k",
        "simulation", "window_digest", "y_m"
    } <= window.model_fields_set
    assert window.digest != Sample().digest
    assert window.window_digest not in (None, Sample().window_digest)
    assert (window.times_s, window.x_m) == (Sample().times_s, Sample().x_m)
    assert window.path.parent == Sample().path.parent
    assert pick.reason and not pick.reason.endswith(".")


def test_the_fires_are_declared_once_as_chosen_or_held_out():
    """
    Asserts that the one record declaring the fires holds the sample alone
    as a window the settings are chosen on and every pick's window as held
    out, in the order the picks are declared, that no window sits in both
    sets, and that each file is pinned to a digest of its own.
    """
    fires = Fires()

    assert fires.sets == {
        "chosen"   : (Sample(),),
        "held out" : tuple(pick.window for pick in fires.held_out)
    }
    assert list(fires.windows) == [pick.window.simulation for pick in fires.held_out]
    assert Sample().simulation not in fires.windows
    assert Sample() not in fires.sets["held out"]
    assert len(
        {window.digest for windows in fires.sets.values() for window in windows}
    ) == 1 + len(fires.held_out)


def test_the_held_out_set_spans_the_winds_the_soundings_and_the_firelines():
    """
    Asserts that the held-out windows reach the lowest and the highest wind
    the dataset starts a simulation from and hold at least two soundings and
    two fireline lengths.
    """
    conditions = [window.conditions for window in Fires().windows.values()]

    assert {held.wind_m_s for held in conditions} >= set(Fires.winds_m_s)
    assert Fires.winds_m_s == (3.0, 12.0)
    assert len({held.sounding for held in conditions}) >= 2
    assert len({held.fireline_km for held in conditions}) >= 2


@mark.parametrize(
    ("simulations", "message"),
    [
        param(
            ("wrfout_W4F7R0", "wrfout_W12F7R4L4"),
            r"spans winds of \[4.0, 12.0\] m/s, missing the dataset's lowest or "
            "highest, 3 and 12 m/s",
            id = "short-of-the-lowest-wind"
        ),
        param(
            ("wrfout_W3F7R0", "wrfout_W11F7R4L4"),
            r"spans winds of \[3.0, 11.0\] m/s, missing",
            id = "short-of-the-highest-wind"
        ),
        param(
            ("wrfout_W3F7R0", "wrfout_W12F7R0L4"),
            "spans fewer than two soundings",
            id = "under-one-sounding"
        ),
        param(
            ("wrfout_W3F7R0", "wrfout_W12F7R4"),
            "spans fewer than two fireline lengths",
            id = "at-one-fireline-length"
        ),
        param(
            ("wrfout_W3F7R0", "wrfout_W12F7R4L4", Sample().simulation),
            f"cuts a window from the sample's own simulation, `{Sample().simulation}`",
            id = "holding-out-the-sample-s-simulation"
        ),
        param(
            ("wrfout_W3F7R0", "wrfout_W12F7R4L4", "wrfout_W3F7R0"),
            "cuts two windows from one simulation, and writes two windows to one file",
            id = "cutting-one-simulation-twice"
        ),
        param(
            (),
            "missing the dataset's lowest or highest, 3 and 12 m/s, and spans fewer "
            "than two soundings, and spans fewer than two fireline lengths",
            id = "holding-nothing-out"
        )
    ]
)
def test_a_set_missing_its_span_is_refused_naming_each_failure(
    message     : str,
    simulations : tuple[str, ...]
):
    """
    Asserts that a held-out set missing either end of the winds, a second
    sounding, or a second fireline length, or sharing a simulation with the
    sample or between two of its windows, is refused with a message naming
    each failure.
    """
    with raises(ValidationError, match=message):
        Fires(held_out=picked(*simulations))


def test_two_windows_written_to_one_file_are_refused():
    """
    Asserts that a held-out window written to the file of the sample is
    refused, since a fetch of one would replace the other.
    """
    first, second = picked("wrfout_W3F7R0", "wrfout_W12F7R4L4")
    shared        = Pick(
        reason = second.reason,
        window = second.window.model_copy(update={"file": Sample().file})
    )

    with raises(ValidationError, match="writes two windows to one file"):
        Fires(held_out=(first, shared))


@mark.parametrize("name", list(Fires().windows))
@mark.parametrize(
    "prefix",
    [
        param("", id="a-bare-name"),
        param("/data/full/", id="a-path"),
        param("https://dataset.test/published/", id="an-address")
    ]
)
def test_a_held_out_window_is_found_by_the_output_it_is_cut_from(
    name   : str,
    prefix : str
):
    """
    Asserts that each held-out window is found from a path or an address
    naming the output it is cut from.
    """
    assert Fires().cut_from(f"{prefix}{name}") == Fires().windows[name]


@mark.parametrize(
    "source",
    [
        param(Sample().simulation, id="the-sample-s-output"),
        param("https://dataset.test/wrfout_W6F7R4", id="an-output-not-picked")
    ]
)
def test_an_output_no_window_is_cut_from_is_refused_naming_each_that_is(source: str):
    """
    Asserts that an output no held-out window is cut from, the sample's
    among them, is refused with a message naming it beside each output one
    is cut from.
    """
    listed = ", ".join(f"`{name}`" for name in Fires().windows)

    with raises(
        ValueError,
        match = f"`{output_name(source)}` is not an output.*{listed}"
    ):
        Fires().cut_from(source)
