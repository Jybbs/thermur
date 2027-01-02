"""
Pins how `staged` publishes a completed file, the encoding `compressed`
gives a variable beneath the caller's own, and the missing values
`source_encoding` keeps.
"""

from collections.abc import Mapping
from numpy           import arange, nan
from os              import umask
from pathlib         import Path
from pytest          import mark, param
from xarray          import Dataset, Variable, load_dataset
from xarray.testing  import assert_identical

from thermur.pipeline.files import compressed, source_encoding, staged


@mark.parametrize(
    ("encoding", "override", "expected"),
    [
        param(
            {"contiguous": True, "dtype": "int16"},
            frozendict(),
            {
                "complevel" : 4,
                "dtype"     : "int16",
                "shuffle"   : True,
                "zlib"      : True
            },
            id = "none"
        ),
        param(
            {"contiguous": True, "dtype": "int16"},
            frozendict(complevel=9),
            {
                "complevel" : 9,
                "dtype"     : "int16",
                "shuffle"   : True,
                "zlib"      : True
            },
            id = "level"
        ),
        param(
            {
                "complevel"  : 2,
                "dtype"      : "int16",
                "fletcher32" : True,
                "shuffle"    : True,
                "zlib"       : True,
                "chunksizes" : (3,)
            },
            frozendict(contiguous=True),
            {"contiguous": True, "dtype": "int16"},
            id = "contiguous"
        ),
        param(
            {
                "complevel"  : 0,
                "contiguous" : True,
                "dtype"      : "int16",
                "shuffle"    : False
            },
            frozendict(compression="zstd"),
            {"compression": "zstd", "dtype": "int16"},
            id = "filter"
        ),
        param(
            {"complevel": 2, "dtype": "int16", "zlib": True},
            frozendict(compression="zstd"),
            {"complevel": 2, "compression": "zstd", "dtype": "int16"},
            id = "filter-replaced"
        ),
        param(
            {"contiguous": True, "dtype": "int16"},
            frozendict(zlib=False),
            {"dtype": "int16", "zlib": False},
            id = "disabled"
        ),
        param(
            {"compression": "zlib", "dtype": "int16"},
            frozendict(zlib=False),
            {"dtype": "int16", "zlib": False},
            id = "disabled-by-another-key"
        ),
        param(
            {"zlib": False},
            frozendict(),
            {"zlib": False},
            id = "disabled-in-memory"
        ),
        param(
            {"compression": None},
            frozendict(),
            {"compression": None},
            id = "no-compressor-in-memory"
        ),
        param(
            {
                "complevel"             : 0,
                "shuffle"               : False,
                "szip_coding"           : "nn",
                "szip_pixels_per_block" : 8,
                "szip": {"coding": "nn", "pixels_per_block": 8}
            },
            frozendict(zlib=True),
            {"zlib": True},
            id = "replace-szip"
        ),
        param(
            {
                "blosc_shuffle" : 2,
                "complevel"     : 8,
                "shuffle"       : False,
                "blosc"         : {"compressor": "blosc_lz4", "shuffle": 2}
            },
            frozendict(compression="zlib", complevel=6),
            {"complevel": 6, "compression": "zlib"},
            id = "replace-blosc"
        )
    ]
)
def test_the_caller_s_override_decides_whether_zlib_joins_the_encoding(
    encoding : Mapping[str, object],
    expected : dict[str, object],
    override : Mapping[str, object]
):
    """
    Asserts that the caller can change the level, select another filter,
    turn off the filter the variable carries under either of its keys, or
    set contiguous storage, the variable keeping its dtype throughout.
    """
    assert compressed(encoding, override) == expected


@mark.parametrize(
    ("key", "settings"),
    [
        param(
            "szip",
            {"compression": "szip", "szip_coding": "ec", "szip_pixels_per_block": 16},
            id = "szip"
        ),
        param(
            "blosc",
            {"blosc_shuffle": 2, "complevel": 6, "compression": "blosc_lz4"},
            id = "blosc"
        )
    ]
)
def test_a_reopened_filter_keeps_its_settings(
    key      : str,
    settings : dict[str, object],
    tmp_path : Path
):
    """
    Asserts that saving a reopened variable preserves its SZIP coding and
    block size or its Blosc compressor, shuffle, and level.
    """
    source = tmp_path / "source.nc"
    target = tmp_path / "target.nc"
    table  = Dataset({"t": ("x", arange(128, dtype="int32"))})
    table.to_netcdf(source, encoding={"t": settings}, engine="netcdf4")
    opened = load_dataset(source, engine="netcdf4")
    before = opened.t.encoding.copy()
    assert before[key]

    opened.t.encoding = compressed(opened.t.encoding)
    opened.to_netcdf(target, engine="netcdf4")

    read = load_dataset(target, engine="netcdf4")
    assert_identical(read, table)
    assert read.t.encoding[key] == before[key]
    assert read.t.encoding["complevel"] == before["complevel"]


@mark.parametrize(
    ("override", "expected"),
    [
        param(frozendict(), {"dtype": "int16"}, id = "none"),
        param(frozendict(zlib=True), {"dtype": "int16", "zlib": True}, id = "filter")
    ]
)
def test_a_variable_without_the_default_takes_only_the_caller_s_filter(
    expected : dict[str, object],
    override : Mapping[str, object]
):
    """
    Asserts that turning `default` off leaves an uncompressed variable
    without a filter until the caller sets one, which then drops the
    contiguous layout and the level its file recorded.
    """
    assert compressed(
        {
            "complevel"  : 0,
            "contiguous" : True,
            "dtype"      : "int16",
            "zlib"       : False
        },
        override,
        default = False
    ) == expected


@mark.parametrize(
    ("fill", "missing", "kept"),
    [
        param(-1, -1, True, id="equal-numbers"),
        param(-1, -2, False, id="different-numbers"),
        param(-1, [-1, -2], False, id="several-numbers"),
        param(nan, nan, True, id="equal-nan"),
        param(b"a", b"a", True, id="equal-text"),
        param(b"a", b"b", False, id="different-text")
    ]
)
def test_a_source_missing_value_stays_only_where_it_equals_the_fill(
    fill    : object,
    kept    : bool,
    missing : object
):
    """
    Asserts that two source markers stay together only where they are equal,
    whether they hold numbers or text, and that the variable keeps its own
    encoding.
    """
    markers  = {"_FillValue": fill, "missing_value": missing}
    values   = [b"x", b"y"] if isinstance(fill, bytes) else [0.0, 1.0]
    variable = Variable("x", values, encoding=markers)

    encoding = source_encoding("t", {"complevel": 7}, frozenset(), variable)

    assert encoding.keys() == ({*markers} if kept else {"_FillValue"})
    assert variable.encoding == markers


def test_a_published_file_takes_the_mode_a_direct_write_gives(tmp_path: Path):
    """
    Asserts that a published file carries the permissions the umask gives a
    file written straight to its path, so whoever could read a direct write
    can read the published one.
    """
    direct, published = tmp_path / "direct", tmp_path / "published"
    previous          = umask(0o027)
    try:
        direct.write_bytes(b"x")
        with staged(published) as path:
            path.write_bytes(b"x")
    finally:
        umask(previous)

    assert published.stat().st_mode == direct.stat().st_mode
