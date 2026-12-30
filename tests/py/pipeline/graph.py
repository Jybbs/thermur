"""
Pins the graph's contract, covering the fingerprints Hamilton's cache reads
for arrays, datasets, records, components, and paths, the NetCDF saver and
loaders, the modules a graph reads by default, which nodes a rerun reads
back from the cache and as which type, what a new `uv.lock`, a new path
setting, or an edit to a component's code computes again, the digest each
step reads, which calls the graph refuses, where the recorder files a run,
and what a recorded run keeps.
"""

from collections.abc     import Callable, Mapping
from common.cached       import Pitch
from common.declarations import PACKAGED
from common.drones       import small
from common.edits        import edit
from common.runs         import computed
from common.settings     import Tuned
from contextlib          import closing
from dataclasses         import make_dataclass
from decimal             import Decimal
from enum                import IntEnum, StrEnum
from equinox             import Module
from functools           import partial
from gc import collect
from hamilton.caching.fingerprinting import UNHASHABLE, hash_value
from hamilton.caching.stores.base    import ResultRetrievalError
from hamilton.function_modifiers     import cache
from importlib         import import_module
from jax               import Array, numpy
from json              import loads
from netCDF4           import default_fillvals
from numpy             import append, arange, asarray, copysign, float32, int32, int64, linspace, nan, ones, zeros
from pathlib           import Path
from pickle            import dumps
from pydantic          import BaseModel, HttpUrl, create_model
from pytest            import Config, FixtureRequest, MonkeyPatch, fixture, mark, param, raises, warns
from sqlite3           import OperationalError, connect
from threading         import Thread
from unittest.mock     import Mock
from uuid              import UUID
from xarray            import DataArray, DataTree, Dataset, SerializationWarning, Variable, load_dataset, open_dataset
from xarray.core.utils import Frozen
from xarray.testing    import assert_identical

from thermur.controller.components import Constant
from thermur.pipeline.graph    import (
    CacheConnection,
    Graph,
    NetcdfReader,
    NetcdfTreeReader,
    NetcdfWriter,
    Recorder,
    fingerprint,
    tagged
)
from thermur.pipeline.schemas  import Run
from thermur.pipeline.settings import Settings
from thermur.repo.checkout     import Checkout

pytestmark = mark.reads(*PACKAGED)


class Bare(BaseModel):
    """
    A record declaring no field.
    """


class Holder(Module):
    """
    A record of the numerical core holding one JAX array.
    """

    values: Array
    """
    The array the record holds.
    """


@fixture(ids=["dataset", "tree"], params=[None, "/child/leaf"])
def save_group(
    monkeypatch : MonkeyPatch,
    request     : FixtureRequest,
    tmp_path    : Path
) -> Callable[..., Dataset]:
    """
    Saves a table alone or in a grandchild group and reads it back.
    """
    group  = request.param
    writer = NetcdfWriter(path=str(tmp_path / "saved.nc"))

    def save(table: Dataset, **options: object) -> Dataset:
        """
        Applies the encoding and unlimited dimensions to the saved group.
        """
        if group:
            options = {key: {group: value} for key, value in options.items()}
        monkeypatch.setattr(NetcdfWriter, "options", writer.options | options)
        writer.save_data(DataTree.from_dict({group: table}) if group else table)
        return load_dataset(writer.path, engine="netcdf4", group=group)

    return save


@fixture
def graphed(clone: Checkout) -> Callable[..., Graph]:
    """
    Binds the clone and the modules holding the pipeline's digests and
    the stand-in steps, so a case builds a graph naming only the fields
    it varies.
    """
    return partial(
        Graph,
        checkout = clone,
        modules  = ("thermur.pipeline.steps", "common.steps")
    )


@fixture
def fingerprinted() -> Callable[[object], str]:
    """
    Runs `thermur.pipeline.graph`, whose fingerprints register with Hamilton
    as the module runs, which a lazy import of the module leaves undone.

    Returns:
        Hamilton's `hash_value`, fingerprinting each value as the cache does.
    """
    import_module("thermur.pipeline.graph")
    return hash_value


@mark.parametrize(
    ("one", "other"),
    [
        param(zeros((2, 3)), zeros((3, 2)), id="numpy-shape"),
        param(zeros(3, int32), zeros(3, float32), id="numpy-dtype"),
        param(numpy.zeros(3), numpy.ones(3), id="jax-values"),
        param(numpy.zeros((2, 3)), numpy.zeros((3, 2)), id="jax-shape"),
        param(
            Dataset({"t": ("x", zeros(3))}),
            Dataset({"t": ("x", ones(3))}),
            id = "dataset-values"
        ),
        param(DataArray(zeros(3)), DataArray(ones(3)), id="data-array-values"),
        param(
            Dataset({"t": ("x", zeros(3))}),
            Dataset({"t": ("y", zeros(3))}),
            id = "dataset-dimensions"
        ),
        param(
            Dataset({"t": ("x", zeros(3))}, attrs={"units": "K"}),
            Dataset({"t": ("x", zeros(3))}, attrs={"units": "C"}),
            id = "dataset-attributes"
        ),
        param(
            DataArray(zeros(3), name="t"),
            DataArray(zeros(3), name="u"),
            id = "data-array-name"
        ),
        param(
            DataTree.from_dict({"/child": Dataset({"t": ("x", zeros(3))})}),
            DataTree.from_dict({"/child": Dataset({"t": ("x", ones(3))})}),
            id = "tree-child-values"
        ),
        param(
            Tuned.model_construct(coupling=Constant(coupling_per_s=1.0)),
            Tuned.model_construct(coupling=Constant(coupling_per_s=2.0)),
            id = "record-component"
        ),
        param(
            DataTree(Dataset({"t": ("x", zeros(3))})),
            DataTree(Dataset({"t": ("x", ones(3))})),
            id = "tree-values"
        ),
        param(
            DataTree(Dataset({"t": ("x", zeros(3))}, attrs={"units": "K"})),
            DataTree(Dataset({"t": ("x", zeros(3))}, attrs={"units": "C"})),
            id = "tree-attributes"
        ),
        param(Holder(numpy.zeros(3)), Holder(numpy.ones(3)), id="module-values"),
        param(
            Tuned.model_construct(radius_m=1.0),
            Tuned.model_construct(radius_m=2.0),
            id = "record-values"
        ),
        param(
            Tuned.model_construct(source=Path("a.nc")),
            Tuned.model_construct(source=Path("b.nc")),
            id = "record-path"
        ),
        param(Path("a.nc"), Path("b.nc"), id="path"),
        param(Decimal("1.1"), Decimal("1.2"), id="decimal"),
        param(UUID(int=1), UUID(int=2), id="uuid"),
        param(1 + 2j, 1 + 3j, id="complex"),
        param(int64(3), int64(4), id="numpy-scalar"),
        param(
            HttpUrl("https://a.example/x"),
            HttpUrl("https://b.example/y"),
            id = "url"
        )
    ]
)
def test_values_differing_in_any_part_fingerprint_apart(
    fingerprinted : Callable[[object], str],
    one           : object,
    other         : object
):
    """
    Asserts that arrays sharing their bytes but not their shape or dtype,
    and arrays, datasets, trees, records, paths, URLs, and scalars differing
    in a value, a dimension, an attribute, or a name, each fingerprint
    apart.
    """
    assert fingerprinted(one) != fingerprinted(other)


@mark.parametrize(
    ("one", "other"),
    [
        param(zeros(3, float32), numpy.zeros(3), id="numpy-jax"),
        param(int64(0), zeros((), int64), id="numpy-scalar-array"),
        param(Constant(), Pitch(), id="components"),
        param(Bare(), Settings.model_construct(), id="records"),
        param(
            Bare(),
            create_model(Bare.__name__, __module__="common.settings")(),
            id = "namesakes"
        ),
        param(
            Tuned.model_construct(),
            Tuned.model_construct().model_dump(),
            id = "record-dump"
        ),
        param(
            make_dataclass("Left", ["x"])(1),
            make_dataclass("Right", ["x"])(1),
            id = "dataclasses"
        ),
        param([1, 2], (1, 2), id="list-tuple"),
        param(1, "1", id="number-text"),
        param(True, "True", id="flag-text"),
        param(1.0, b"1.0", id="number-bytes"),
        param(IntEnum("Level", {"ONE": 1}).ONE, 1, id="int-enum"),
        param(StrEnum("Kind", {"A": "a"}).A, "a", id="str-enum"),
        param({1}, frozenset({1}), id="sets")
    ]
)
def test_values_of_different_types_fingerprint_apart(
    fingerprinted : Callable[[object], str],
    one           : object,
    other         : object
):
    """
    Asserts that two values holding the same contents under different types,
    or under two classes of one name in two modules, fingerprint apart, so
    the cache never returns one node's result as another's.
    """
    assert fingerprinted(one) != fingerprinted(other)


@mark.parametrize(
    "made",
    [
        param(lambda: zeros((2, 3)), id="numpy"),
        param(lambda: numpy.arange(3.0), id="jax"),
        param(
            lambda: Dataset({"t": ("x", zeros(3))}, attrs={"units": "K"}),
            id = "dataset"
        ),
        param(lambda: DataTree(Dataset({"t": ("x", zeros(3))})), id="tree"),
        param(lambda: Tuned(radius_m=1.0), id="record"),
        param(lambda: Constant(coupling_per_s=2.0), id="component"),
        param(lambda: Path("a.nc"), id="path"),
        param(lambda: int64(3), id="numpy-scalar"),
        param(lambda: [1, (2.0, "3"), {"x": {4}}], id="collection"),
        param(lambda: HttpUrl("https://a.example/x"), id="url")
    ]
)
def test_equal_values_fingerprint_alike(
    fingerprinted : Callable[[object], str],
    made          : Callable[[], object]
):
    """
    Asserts that two values built alike fingerprint alike, so a rerun reads
    a result back.
    """
    assert fingerprinted(made()) == fingerprinted(made())


def test_a_cache_connection_that_fails_to_open_raises_only_its_error(tmp_path: Path):
    """
    Asserts that a `CacheConnection` on a path SQLite cannot open raises its
    `OperationalError` and leaves nothing for its deallocator to report.
    """
    with raises(OperationalError):
        connect(tmp_path / "missing/store.db", factory=CacheConnection)

    collect()


@mark.parametrize(
    ("data", "reader"),
    [
        param(
            Dataset({"t": ("x", ones(3))}, attrs={"units": "K"}),
            NetcdfReader,
            id = "dataset"
        ),
        param(
            Dataset({"t": ("x", ones(3)), "z": ("x", ones(3) * (1 - 2j))}),
            NetcdfReader,
            id = "complex-dataset"
        ),
        param(
            DataTree.from_dict(
                {"/": Dataset(), "/child": Dataset({"t": ("x", ones(3))})}
            ),
            NetcdfTreeReader,
            id = "tree"
        ),
        param(
            DataTree.from_dict(
                {"/": Dataset(), "/child": Dataset({"z": ("x", ones(3) * (1 - 2j))})}
            ),
            NetcdfTreeReader,
            id = "complex-tree"
        )
    ]
)
def test_the_saver_writes_a_file_its_loader_reads_back_whole(
    data     : Dataset | DataTree,
    reader   : type[NetcdfReader | NetcdfTreeReader],
    tmp_path : Path
):
    """
    Asserts that the saver writes a dataset or a tree, a complex variable
    included, into a NetCDF file that the loader for its type opens back
    identical, each returning the path it reached.
    """
    path = str(tmp_path / "saved.nc")

    assert NetcdfWriter(path=path).save_data(data) == {"path": path}
    read, metadata = reader(path=path).load_data(type(data))
    with read:
        assert metadata == {"path": path}
        assert_identical(read, data)


@mark.parametrize(
    ("data", "reader", "name"),
    [
        param(
            Dataset({"t": ("x", append([nan, -0.0], linspace(250, 320, 1 << 16)))}),
            NetcdfReader,
            "t",
            id = "dataset"
        ),
        param(
            DataTree.from_dict(
                {
                    "/"      : Dataset(),
                    "/child" : Dataset(
                        {"t": ("x", append([nan, -0.0], linspace(250, 320, 1 << 16)))}
                    )
                }
            ),
            NetcdfTreeReader,
            "child/t",
            id = "tree"
        )
    ]
)
def test_a_compressed_save_reads_back_bit_for_bit_and_smaller(
    data     : Dataset | DataTree,
    name     : str,
    reader   : type[NetcdfReader | NetcdfTreeReader],
    tmp_path : Path
):
    """
    Asserts that the saver's compressed file reads back with every bit of
    its values unchanged, a NaN and a negative zero included, and takes
    under half the space of the same data written uncompressed.
    """
    path, plain = tmp_path / "compressed.nc", tmp_path / "plain.nc"
    NetcdfWriter(path=str(path)).save_data(data)
    data.to_netcdf(plain, auto_complex=True, engine="netcdf4")
    read, _ = reader(path=str(path)).load_data(type(data))
    with read:
        assert read[name].values.tobytes() == data[name].values.tobytes()

    assert path.stat().st_size < plain.stat().st_size / 2


@mark.parametrize("tree", [False, True])
def test_file_options_and_writer_overrides_replace_the_source_layout(
    monkeypatch : MonkeyPatch,
    tmp_path    : Path,
    tree        : bool
):
    """
    Asserts that a variable stored uncompressed can take a filter and a
    chunked one can become contiguous, the writer's `encoding` setting the
    level and leaving the shuffle its file options set, disabling a filter
    alongside chunking or checksum dropping contiguous storage, with every
    value unchanged bit for bit.
    """
    source, target = tmp_path / "source.nc", tmp_path / "target.nc"
    values         = Dataset(
        {
            name: ("x", [1.0, -0.0, 3.0])
            for name in ("a", "b", "c", "d", "e", "f", "g", "h", "i", "j")
        }
    )
    values.to_netcdf(
        source,
        encoding = {"b": {"zlib": True}, "h": {"zlib": True, "chunksizes": (2,)}},
        engine   = "netcdf4"
    )
    base = {
        "a" : {"compression": "zlib", "missing_value": -1.0, "shuffle": False},
        "b" : {"contiguous": True},
        "c" : {"_FillValue": -1.0, "complevel": 6},
        "d" : {"chunksizes": (2,)},
        "e" : {"compression": "zlib"},
        "f" : {"compression": None},
        "g" : {"contiguous": True},
        "h" : {"contiguous": True},
        "i" : {"contiguous": True},
        "j" : {"contiguous": True}
    }
    override = {
        "a" : {"_FillValue": -2.0, "complevel": 7},
        "c" : {"missing_value": -2.0},
        "d" : {"contiguous": True},
        "e" : {"zlib": False},
        "f" : {"dtype": "float32"},
        "g" : {"dtype": "float32"},
        "h" : {"zlib": False},
        "i" : {"zlib": False, "chunksizes": (2,)},
        "j" : {"fletcher32": True, "zlib": False}
    }
    writer = NetcdfWriter(
        encoding = {"/child": override} if tree else override,
        path     = str(target)
    )
    options = writer.options | {"encoding": {"/child": base} if tree else base}
    monkeypatch.setattr(NetcdfWriter, "options", options)
    with open_dataset(source, engine="netcdf4") as data:
        writer.save_data(DataTree.from_dict({"/child": data}) if tree else data)

    with open_dataset(
        target,
        engine = "netcdf4",
        group  = "child" if tree else None
    ) as read:
        assert {
            name: tuple(
                read[name].encoding[key]
                for key in ("complevel", "contiguous", "shuffle", "zlib")
            )
            for name in read.data_vars
        } == {
            "a" : (7, False, False, True),
            "b" : (0, True, False, False),
            "c" : (6, False, True, True),
            "d" : (0, True, False, False),
            "e" : (0, True, False, False),
            "f" : (0, True, False, False),
            "g" : (0, True, False, False),
            "h" : (0, True, False, False),
            "i" : (0, False, False, False),
            "j" : (0, False, False, False)
        }
        assert read["a"].encoding["_FillValue"] == -2.0
        assert "missing_value" not in read["a"].encoding
        assert read["c"].encoding["missing_value"] == -2.0
        assert "_FillValue" not in read["c"].encoding
        assert_identical(read, values)
        assert read["i"].encoding["chunksizes"] == (2,)
        assert read["j"].encoding["fletcher32"] is True
        assert (str(read["f"].dtype), str(read["g"].dtype)) == ("float32", "float32")
        assert {name: read[name].values.tobytes() for name in read.data_vars} == {
            name: (
                values[name].values.astype("float32").tobytes()
                if name in {"f", "g"}
                else values[name].values.tobytes()
            )
            for name in values.data_vars
        }


@mark.parametrize(
    ("data", "reader", "encoding", "expected"),
    [
        param(
            Dataset({"t": ("x", ones(3)), "z": ("x", ones(3) * (1 - 2j))}),
            NetcdfReader,
            {},
            {"t": (4, "float64", True, True), "z": (4, "complex128", True, True)},
            id = "dataset"
        ),
        param(
            Dataset({"t": ("x", ones(3)), "z": ("x", ones(3))}),
            NetcdfReader,
            {"t": {"complevel": 9}},
            {"t": (9, "float64", True, True), "z": (4, "float64", True, True)},
            id = "dataset-override"
        ),
        param(
            Dataset({"t": ("x", ones(3))}),
            NetcdfReader,
            {"t": Frozen({"complevel": 7})},
            {"t": (7, "float64", True, True)},
            id = "mapping-override"
        ),
        param(
            Dataset({"t": ("x", ones(3)), "z": ("x", ones(3))}),
            NetcdfReader,
            {"t": {"contiguous": True}},
            {"t": (0, "float64", False, False), "z": (4, "float64", True, True)},
            id = "contiguous-override"
        ),
        param(
            Dataset({"t": ("x", ones(3))}, coords={"x": [1.0, 2.0, 3.0]}),
            NetcdfReader,
            {"x": {"dtype": "float32"}},
            {"t": (4, "float64", True, True), "x": (0, "float32", False, False)},
            id = "coordinate-override"
        ),
        param(
            Dataset(
                {"t": ("x", ones(3))},
                coords = {
                    "x": Variable("x", [1.0, 2.0, 3.0], encoding={"contiguous": True})
                }
            ),
            NetcdfReader,
            {"x": {"zlib": True}},
            {"t": (4, "float64", True, True), "x": (4, "float64", True, True)},
            id = "coordinate-filter"
        ),
        param(
            Dataset(
                {"t": Variable("x", ones(3), encoding={"compression": "zlib"})}
            ),
            NetcdfReader,
            {"t": {"zlib": False}},
            {"t": (0, "float64", False, False)},
            id = "disabled-override"
        ),
        param(
            DataTree.from_dict(
                {
                    "/"      : Dataset({"r": ("x", ones(3))}),
                    "/child" : Dataset({"t": ("x", ones(3) * (1 - 2j))})
                }
            ),
            NetcdfTreeReader,
            {},
            {"child/t": (4, "complex128", True, True), "r": (4, "float64", True, True)},
            id = "tree"
        ),
        param(
            DataTree.from_dict(
                {
                    "/"      : Dataset({"r": ("x", ones(3))}),
                    "/child" : Dataset({"t": ("x", ones(3))})
                }
            ),
            NetcdfTreeReader,
            {"/child": {"t": {"complevel": 9}}},
            {"child/t": (9, "float64", True, True), "r": (4, "float64", True, True)},
            id = "tree-override"
        )
    ]
)
def test_the_saver_compresses_each_data_variable_beneath_the_caller_s_encoding(
    data     : Dataset | DataTree,
    encoding : Mapping[str, Mapping[str, object]],
    expected : dict[str, tuple[int, str, bool, bool]],
    reader   : type[NetcdfReader | NetcdfTreeReader],
    tmp_path : Path
):
    """
    Asserts that the saver writes each data variable of a dataset or of
    each group of a tree with zlib at level 4 behind a byte shuffle, an
    encoding the caller sets on a variable taking its place key by key, and
    a coordinate staying uncompressed until the caller sets a filter on it,
    even one its source stored contiguously.
    """
    path = str(tmp_path / "saved.nc")
    NetcdfWriter(encoding=encoding, path=path).save_data(data)
    read, _ = reader(path=path).load_data(type(data))
    with read:
        assert {
            name: (
                read[name].encoding["complevel"],
                str(read[name].dtype),
                read[name].encoding["shuffle"],
                read[name].encoding["zlib"]
            )
            for name in expected
        } == expected


@mark.parametrize(
    ("data", "reader", "names"),
    [
        param(
            Dataset(
                {
                    "q" : Variable(
                        "x",
                        [1.0, 2.5, nan],
                        encoding = {
                            "_FillValue"   : -999,
                            "complevel"    : 2,
                            "dtype"        : "int16",
                            "scale_factor" : 0.5,
                            "zlib"         : True
                        }
                    ),
                    "u" : Variable(
                        "x",
                        ones(3),
                        encoding = {
                            "complevel"  : 0,
                            "contiguous" : True,
                            "shuffle"    : False,
                            "zlib"       : False
                        }
                    )
                }
            ),
            NetcdfReader,
            ("q", "u"),
            id = "dataset"
        ),
        param(
            DataTree.from_dict(
                {
                    "/"      : Dataset(),
                    "/child" : Dataset(
                        {
                            "q" : Variable(
                                "x",
                                [1.0, 2.5, nan],
                                encoding = {
                                    "_FillValue"   : -999,
                                    "complevel"    : 2,
                                    "dtype"        : "int16",
                                    "scale_factor" : 0.5,
                                    "zlib"         : True
                                }
                            ),
                            "u" : Variable(
                                "x",
                                ones(3),
                                encoding = {
                                    "complevel"  : 0,
                                    "contiguous" : True,
                                    "shuffle"    : False,
                                    "zlib"       : False
                                }
                            )
                        }
                    )
                }
            ),
            NetcdfTreeReader,
            ("child/q", "child/u"),
            id = "tree"
        )
    ]
)
def test_the_saver_keeps_the_encoding_each_variable_carries(
    data     : Dataset | DataTree,
    names    : tuple[str, str],
    reader   : type[NetcdfReader | NetcdfTreeReader],
    tmp_path : Path
):
    """
    Asserts that a data variable whose encoding turns on zlib keeps its
    packed `int16` type, its fill value, its scale factor, and its level,
    whereas one whose encoding records a contiguous, uncompressed layout
    takes zlib at level 4 behind a byte shuffle, the encoding of the data
    handed in staying as it was.
    """
    packed, plain = names
    before        = {name: dict(data[name].encoding) for name in names}
    path          = str(tmp_path / "saved.nc")
    NetcdfWriter(path=path).save_data(data)
    read, _ = reader(path=path).load_data(type(data))
    with read:
        assert {
            key: read[packed].encoding[key]
            for key in ("_FillValue", "complevel", "dtype", "scale_factor", "zlib")
        } == {
            "_FillValue"   : -999,
            "complevel"    : 2,
            "dtype"        : "int16",
            "scale_factor" : 0.5,
            "zlib"         : True
        }
        assert {
            key: read[plain].encoding[key]
            for key in ("complevel", "contiguous", "shuffle", "zlib")
        } == {
            "complevel"  : 4,
            "contiguous" : False,
            "shuffle"    : True,
            "zlib"       : True
        }
        assert_identical(read[packed], data[packed])
        assert_identical(read[plain], data[plain])

    assert {name: data[name].encoding for name in names} == before


@mark.parametrize(
    ("data", "encoding"),
    [
        param(
            Dataset({"t": ("x", ones(3))}),
            {"w": {"complevel": 9}},
            id = "dataset-variable"
        ),
        param(
            DataTree.from_dict({"/child": Dataset({"t": ("x", ones(3))})}),
            {"/chlid": {"t": {"complevel": 9}}},
            id = "tree-group"
        ),
        param(
            DataTree.from_dict({"/child": Dataset({"t": ("x", ones(3))})}),
            {"/child": {"w": {"complevel": 9}}},
            id = "tree-variable"
        ),
        param(
            DataTree.from_dict(
                {
                    "/"      : Dataset(coords={"x": [1.0, 2.0]}),
                    "/child" : Dataset({"t": ("x", ones(2))})
                }
            ),
            {"/child": {"x": {"dtype": "float32"}}},
            id = "tree-inherited-coordinate"
        )
    ]
)
def test_an_encoding_naming_what_the_data_lacks_is_refused(
    data     : Dataset | DataTree,
    encoding : Mapping[str, Mapping[str, object]],
    tmp_path : Path
):
    """
    Asserts that an encoding naming a group the data lacks, or a variable
    its group does not write, such as a coordinate a child group inherits
    from the root, raises a `ValueError` and writes no file.
    """
    path = tmp_path / "saved.nc"

    with raises(ValueError, match="^No "):
        NetcdfWriter(encoding=encoding, path=str(path)).save_data(data)

    assert not path.exists()


@mark.parametrize(
    ("tree", "via_options"),
    [
        param(False, False, id="dataset-writer"),
        param(True, False, id="tree-writer"),
        param(False, True, id="dataset-options"),
        param(True, True, id="tree-options")
    ]
)
def test_an_unknown_encoding_option_is_refused(
    monkeypatch : MonkeyPatch,
    tmp_path    : Path,
    tree        : bool,
    via_options : bool
):
    """
    Asserts that an unknown encoding option in either the writer's
    `encoding` or its file options fails xarray's netCDF4 validation and
    writes no file.
    """
    path     = tmp_path / "saved.nc"
    values   = Dataset({"t": ("x", ones(3))})
    data     = DataTree.from_dict({"/child": values}) if tree else values
    encoding = {"/child": {"t": {"bogus": 1}}} if tree else {"t": {"bogus": 1}}
    writer   = NetcdfWriter(
        encoding = {} if via_options else encoding,
        path     = str(path)
    )
    if via_options:
        monkeypatch.setattr(
            NetcdfWriter,
            "options",
            writer.options | {"encoding": encoding}
        )

    with raises(ValueError, match="unexpected encoding parameters.*bogus"):
        writer.save_data(data)

    assert not path.exists()


@mark.parametrize("tree", [False, True])
def test_explicit_chunksizes_survive_slicing_while_stale_source_chunks_drop(
    tmp_path : Path,
    tree     : bool
):
    """
    Asserts that explicit `chunksizes` survive when saving a sliced dataset
    or tree whose `original_shape` differs from its current shape, a
    non-chunking override drops stale source chunk sizes, and an explicit
    chunk size larger than the sliced dimension raises rather than dropping.
    """
    source, target, oversized = (
        tmp_path / "source.nc",
        tmp_path / "target.nc",
        tmp_path / "oversized.nc"
    )
    values = Dataset(
        {name: ("x", [1.0, -0.0, 3.0, 4.0, 5.0, 6.0]) for name in ("a", "b", "c", "d")}
    )
    values.to_netcdf(
        source,
        encoding = {
            "a" : {"zlib": True, "chunksizes": (6,)},
            "c" : {"zlib": True, "chunksizes": (6,)},
            "d" : {"zlib": True, "chunksizes": (6,)}
        },
        engine = "netcdf4"
    )
    override = {
        "a" : {"chunksizes": (2,)},
        "b" : {"chunksizes": (2,)},
        "c" : {"complevel": 7}
    }
    bad = {"a": {"chunksizes": (6,)}}

    with open_dataset(source, engine="netcdf4") as opened:
        sliced = opened.isel(x=slice(0, 4))
        assert sliced["a"].encoding["original_shape"] == (6,)
        payload = DataTree.from_dict({"/child": sliced}) if tree else sliced
        NetcdfWriter(
            encoding = {"/child": override} if tree else override,
            path     = str(target)
        ).save_data(payload)
        with raises(ValueError):
            NetcdfWriter(
                encoding = {"/child": bad} if tree else bad,
                path     = str(oversized)
            ).save_data(payload)
        expected_bytes = {
            name: sliced[name].values.tobytes() for name in sliced.data_vars
        }

    assert not oversized.exists()
    with open_dataset(
        target,
        engine = "netcdf4",
        group  = "child" if tree else None
    ) as read:
        assert read["a"].encoding["chunksizes"] == (2,)
        assert read["a"].encoding["zlib"] is True
        assert read["b"].encoding["chunksizes"] == (2,)
        assert read["b"].encoding["zlib"] is True
        assert read["c"].encoding["complevel"] == 7
        assert read["c"].encoding["chunksizes"] == (4,)
        assert read["d"].encoding["chunksizes"] == (4,)
        assert {
            name: read[name].values.tobytes() for name in read.data_vars
        } == expected_bytes


@mark.parametrize("tree", [False, True])
def test_oversized_source_chunks_on_an_unlimited_dim_drop_on_trees_alone(
    tmp_path : Path,
    tree     : bool
):
    """
    Asserts that an oversized source chunk on a length-4 unlimited dimension
    stays intact when saving a dataset with a `complevel` override, whereas
    saving the same group inside a tree drops the oversized source chunk
    because xarray writes the tree group's dimension as fixed.
    """
    source, target = tmp_path / "source.nc", tmp_path / "target.nc"
    values         = Dataset({"t": ("x", [1.0, -0.0, 3.0, 4.0])})
    values.to_netcdf(
        source,
        encoding       = {"t": {"zlib": True, "chunksizes": (6,)}},
        engine         = "netcdf4",
        unlimited_dims = ["x"]
    )
    override = {"t": {"complevel": 7}}

    with open_dataset(source, engine="netcdf4") as opened:
        assert opened.encoding["unlimited_dims"] == {"x"}
        assert opened["t"].encoding["chunksizes"] == (6,)
        NetcdfWriter(
            encoding = {"/child": override} if tree else override,
            path     = str(target)
        ).save_data(DataTree.from_dict({"/child": opened}) if tree else opened)

    with open_dataset(
        target,
        engine = "netcdf4",
        group  = "child" if tree else None
    ) as read:
        assert read["t"].encoding["complevel"] == 7
        assert read["t"].encoding["zlib"] is True
        assert read["t"].encoding["chunksizes"] == ((4,) if tree else (6,))
        assert read.encoding.get("unlimited_dims", set()) == (
            set() if tree else {"x"}
        )
        assert read["t"].values.tobytes() == values["t"].values.tobytes()


@mark.parametrize("group", [None, "/child/leaf"], ids=["dataset", "tree"])
def test_the_saver_preserves_variable_encodings(group: str | None, tmp_path: Path):
    """
    Asserts that the saver keeps a variable's storage type and honors a
    request to leave another variable uncompressed, without editing either.
    """
    table = Dataset({"t": ("x", ones(3, dtype="float16")), "u": ("x", zeros(3))})
    table.t.encoding["dtype"] = "float32"
    table.u.encoding["zlib"]  = False
    data = DataTree.from_dict({group: table}) if group else table
    path = tmp_path / "saved.nc"

    NetcdfWriter(path=str(path)).save_data(data)

    with open_dataset(path, engine="netcdf4", group=group) as read:
        assert read.t.dtype == float32
        assert read.t.encoding["zlib"]
        assert not read.u.encoding["zlib"]
        assert_identical(read, table)
    source = data[group] if group else data
    assert source.t.encoding == {"dtype": "float32"}
    assert source.u.encoding == {"zlib": False}


@mark.parametrize("marker", ["_FillValue", "missing_value"])
@mark.parametrize("packing", [{"scale_factor": 2.0}, {"add_offset": 1.0}])
def test_repacking_checks_the_inherited_integer_marker(
    marker     : str,
    packing    : dict[str, float],
    save_group : Callable[..., Dataset],
    tmp_path   : Path
):
    """
    Asserts that a valid value packed as one stays visible even where the
    source used one for missing entries, and a safe marker survives.
    """
    source = tmp_path / "source.nc"
    table  = Dataset({"t": ("x", [2.0, 4.0]), "u": ("x", [2.0, nan])})
    for name, fill in (("t", 1), ("u", -1)):
        table[name].encoding.update(
            {
                "add_offset"   : 0.0,
                "dtype"        : "int16",
                "scale_factor" : 1.0,
                marker         : fill
            }
        )
    table.to_netcdf(source, engine="netcdf4")

    with open_dataset(source, engine="netcdf4") as opened:
        read = save_group(opened, encoding={"t": packing, "u": packing})
        assert opened.t.encoding[marker] == 1

    assert_identical(read, table)
    assert read.t.encoding["dtype"] == "int16"
    assert read.t.encoding.get(marker) != 1
    assert read.u.encoding[marker] == -1
    assert packing.items() <= read.t.encoding.items()


@mark.parametrize(
    ("storage", "values", "attributes", "override"),
    [
        param(
            "int16",
            [0, 1],
            {"scale_factor": -0.5},
            {"scale_factor": 0.5},
            id = "signed-zero"
        ),
        param("int64", [2**53 + 1], {}, {"scale_factor": 1.0}, id="promotion"),
        param("float32", [1, 3], {}, {"add_offset": 1e9}, id="offset"),
        param("float32", [1e-20], {}, {"scale_factor": 1e30}, id="scale"),
        param(
            "int16",
            [1, 3],
            {"scale_factor": 1.0},
            {"dtype": "int16", "scale_factor": 2.0},
            id = "explicit"
        ),
        param("float64", [1, 3], {}, {"_FillValue": 1.0}, id="explicit-marker"),
        param("int64", [300], {}, {"dtype": "int8"}, id="overflow"),
        param("float64", [1e100], {}, {"dtype": "float32"}, id="float-overflow"),
        param("float64", [1.6], {}, {"_FillValue": -1, "dtype": "int32"}, id="integer"),
        param("float64", [1.123456789], {}, {"dtype": "float32"}, id="narrow"),
        param(
            "float64",
            [1.123456789],
            {},
            {"least_significant_digit": 1},
            id = "decimal"
        ),
        param("float64", [1.123456789], {}, {"significant_digits": 3}, id="digits"),
        param(
            "int64",
            [2**53 + 1],
            {},
            {"_FillValue": -1, "dtype": "int64"},
            id = "mask"
        ),
        param("timedelta64[ns]", [0, 1, 2], {}, {"scale_factor": 2.0}, id="duration"),
        param("timedelta64[ns]", [0, 1, 2], {}, {"_FillValue": 1}, id="duration-fill"),
        param("datetime64[ns]", [0, 1, 2], {}, {"_FillValue": 1}, id="date-fill")
    ]
)
def test_repacking_preserves_the_previous_file_on_loss(
    attributes : dict[str, float],
    override   : dict[str, object],
    save_group : Callable[..., Dataset],
    storage    : str,
    tmp_path   : Path,
    values     : list[float]
):
    """
    Asserts that packing that changes a number, date, or duration leaves the
    previous file intact.
    """
    source = tmp_path / "source.nc"
    target = tmp_path / "saved.nc"
    table  = Dataset({"t": ("x", asarray(values, dtype=storage), attributes)})
    table.to_netcdf(source, engine="netcdf4")
    opened = load_dataset(source, engine="netcdf4")
    target.write_bytes(b"previous")

    with raises(ValueError, match="Repacking 't'"):
        save_group(opened, encoding={"t": override})

    assert target.read_bytes() == b"previous"


@mark.parametrize(
    "encoding",
    [
        param({"_FillValue": 1.0}, id="fill"),
        param({"missing_value": 1.0}, id="missing"),
        param({"missing_value": [1.0, 2.0]}, id="vector")
    ]
)
def test_compression_checks_markers_even_without_a_source_file(
    encoding   : dict[str, object],
    save_group : Callable[..., Dataset]
):
    """
    Asserts that a marker alone cannot hide a valid value.
    """
    table = Dataset({"t": ("x", [1.0, 2.0])})
    table.t.encoding.update(encoding)
    assert_identical(save_group(table), table)
    assert table.t.encoding == encoding


@mark.parametrize(
    "encoding",
    [
        param({"_FillValue": -9999.0}, id="marker"),
        param({"_FillValue": -1, "dtype": "int16"}, id="packed")
    ]
)
def test_compression_keeps_a_missing_entry_whose_nan_carries_a_sign(
    encoding   : dict[str, object],
    save_group : Callable[..., Dataset]
):
    """
    Asserts that a missing entry stays missing whatever bits its NaN holds.
    """
    table = Dataset({"t": ("x", [copysign(nan, -1.0), 1.0])})
    table.t.encoding.update(encoding)
    assert_identical(save_group(table), table)


def test_a_call_naming_no_step_is_refused(graphed: Callable[..., Graph]):
    """
    Asserts that a call naming no step raises a `ValueError` saying so.
    """
    with raises(ValueError, match="Name at least one step to compute"):
        graphed().compute()


def test_a_child_can_encode_its_own_copy_of_an_inherited_coordinate(
    monkeypatch : MonkeyPatch,
    tmp_path    : Path
):
    """
    Asserts that an encoding for a coordinate written again in a child group
    affects only that copy.
    """
    tree = DataTree.from_dict(
        {
            "/"      : Dataset(coords={"x": [1.0, 2.0]}),
            "/child" : Dataset({"t": ("x", ones(2))})
        }
    )
    writer  = NetcdfWriter(path=str(tmp_path / "saved.nc"))
    options = writer.options | {
        "write_inherited_coords" : True,
        "encoding"               : {"/child": {"x": {"dtype": "float32"}}}
    }
    monkeypatch.setattr(NetcdfWriter, "options", options)

    writer.save_data(tree)

    with (
        open_dataset(writer.path, engine="netcdf4") as root,
        open_dataset(writer.path, engine="netcdf4", group="child") as child
    ):
        assert root.x.dtype == "float64"
        assert child.x.dtype == "float32"
        assert_identical(child.x, root.x)


def test_a_component_s_code_change_computes_the_flight_again(
    clone       : Checkout,
    monkeypatch : MonkeyPatch
):
    """
    Asserts that an edit to a component's code, leaving every field of the
    composite unchanged, computes `flight` again rather than reading back
    the flight the old code flew, with each digest reading the clone's
    source.
    """
    monkeypatch.setattr(
        "thermur.pipeline.schemas.files",
        lambda package: clone.root / "src" / package
    )
    Graph(checkout=clone, settings=small()).compute("flight")
    edit(
        clone,
        "src/thermur/controller/components.py",
        new = "full(observation.distances.shape, 1.0 * self.coupling_per_s)",
        old = "full(observation.distances.shape, self.coupling_per_s)"
    )
    graph = Graph(checkout=clone, settings=small())
    graph.compute("flight")

    assert {"composite", "flight"} <= computed(graph)


def test_a_failed_result_write_publishes_no_metadata(
    graphed     : Callable[..., Graph],
    monkeypatch : MonkeyPatch
):
    """
    Asserts that a failure after the pickled bytes are written leaves
    neither a visible result nor a metadata row.
    """
    graph = graphed(modules=("common.cached",))
    cache = graph.driver.cache
    write = Path.write_bytes

    def failed(self: Path, data: bytes) -> int:
        """
        Fails while writing a cache entry.
        """
        write(self, data)
        raise OSError("full")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_bytes", failed)
        with raises(OSError, match="full"):
            graph.compute("pair_list")
    assert len(cache.metadata_store) == 0
    assert not cache.result_store.exists(hash_value([1, 2]))
    assert graph.compute("pair_list") == {"pair_list": [1, 2]}


@mark.parametrize("override", [{}, {"complevel": 7}])
def test_compression_refuses_edits_outside_the_inherited_scale(
    override   : dict[str, int],
    save_group : Callable[..., Dataset],
    tmp_path   : Path
):
    """
    Asserts that a value between two representable numbers cannot be rounded
    by reusing the source scale.
    """
    source = tmp_path / "source.nc"
    table  = Dataset({"t": ("x", [1.0, 2.0])})
    table.t.encoding.update(_FillValue=-1, dtype="int16", scale_factor=0.5)
    table.to_netcdf(source, engine="netcdf4")
    opened      = load_dataset(source, engine="netcdf4")
    opened.t[0] = 1.125

    with raises(ValueError, match="Repacking 't' as int16"):
        save_group(opened, encoding={"t": override})

    assert not (tmp_path / "saved.nc").exists()


@mark.parametrize("marker", ["_FillValue", "missing_value"])
def test_compression_keeps_edits_that_equal_a_source_marker(
    marker     : str,
    save_group : Callable[..., Dataset],
    tmp_path   : Path
):
    """
    Asserts that editing a number to equal a source marker keeps it distinct
    from a missing entry.
    """
    source = tmp_path / "source.nc"
    table  = Dataset({"t": ("x", [2.0, nan])})
    table.t.encoding.update({"_FillValue": None, marker: 1.0})
    table.to_netcdf(source, engine="netcdf4")
    opened      = load_dataset(source, engine="netcdf4")
    opened.t[0] = 1.0

    read = save_group(opened, encoding={"t": {"complevel": 7}})

    assert_identical(read, opened)
    assert read.t.encoding.get(marker) != 1.0
    assert opened.t.encoding[marker] == 1.0


@mark.parametrize("fill", [None, -999])
@mark.parametrize("packing", [{"scale_factor": 4.0}, {"add_offset": 0.5}])
def test_repacking_refuses_to_round_values_in_inherited_integer_storage(
    fill       : int | None,
    packing    : dict[str, float],
    save_group : Callable[..., Dataset],
    tmp_path   : Path
):
    """
    Asserts that changing the scale or offset cannot silently round values
    that the source stored exactly.
    """
    source = tmp_path / "source.nc"
    table  = Dataset({"t": ("x", asarray([1, 3], dtype="int16"))})
    table.t.attrs["scale_factor"]  = 1.0
    table.t.encoding["_FillValue"] = fill
    table.to_netcdf(source, engine="netcdf4")

    with (
        open_dataset(source, engine="netcdf4") as opened,
        raises(ValueError, match="Repacking 't' as int16")
    ):
        save_group(opened, encoding={"t": packing})

    assert not (tmp_path / "saved.nc").exists()


@mark.parametrize(
    ("scale", "offset", "packing"),
    [
        param(1.0, 2.0**50, {"scale_factor": 2.0}, id="large-offset"),
        param(0.1, 0.0, {"scale_factor": 0.01}, id="last-digit"),
        param(
            0.1,
            273.15,
            {"add_offset": 0.0, "scale_factor": 0.01},
            id = "decimal-offset"
        )
    ]
)
def test_repacking_refuses_even_small_changes_to_decoded_values(
    offset     : float,
    packing    : dict[str, float],
    save_group : Callable[..., Dataset],
    scale      : float,
    tmp_path   : Path
):
    """
    Asserts that neither a large offset nor a finer scale permits a change
    in a decoded value.
    """
    source = tmp_path / "source.nc"
    table  = Dataset({"t": ("x", arange(-3000, 3000, dtype="int32"))})
    table.t.attrs.update(add_offset=offset, scale_factor=scale)
    table.to_netcdf(source, engine="netcdf4")

    with (
        open_dataset(source, engine="netcdf4") as opened,
        raises(ValueError, match="Repacking 't' as int32")
    ):
        save_group(opened, encoding={"t": packing})

    assert not (tmp_path / "saved.nc").exists()


@mark.parametrize("fill", [None, -9999])
@mark.parametrize(
    ("offset", "packing"),
    [
        param(0.0, {"scale_factor": 0.01}, id="finer-scale"),
        param(273.0, {"add_offset": 0.0, "scale_factor": 0.01}, id="moved-offset")
    ]
)
def test_repacking_accepts_the_rounding_of_floating_point_arithmetic(
    fill       : int | None,
    offset     : float,
    packing    : dict[str, float],
    save_group : Callable[..., Dataset],
    tmp_path   : Path
):
    """
    Asserts that rounding during packing is safe when the decoded values are
    identical to those in the source.
    """
    source = tmp_path / "source.nc"
    table  = Dataset({"t": ("x", arange(-3000, 3000, 10, dtype="int32"))})
    table.t.attrs.update(add_offset=offset, scale_factor=0.1)
    table.t.encoding["_FillValue"] = fill
    table.to_netcdf(source, engine="netcdf4")

    with open_dataset(source, engine="netcdf4") as opened:
        read = save_group(opened, encoding={"t": packing})
        assert_identical(opened, read)

    assert read.t.encoding["dtype"] == int32
    assert packing.items() <= read.t.encoding.items()


@mark.parametrize("kind", ["datetime64[ns]", "timedelta64[ns]"])
def test_int64_time_storage_preserves_missing_times_without_a_marker(
    kind       : str,
    save_group : Callable[..., Dataset]
):
    """
    Asserts that the native integer sentinel preserves NaT for both dates
    and durations.
    """
    table = Dataset({"t": ("x", asarray([0, 1, "NaT"], dtype=kind))})
    read  = save_group(table, encoding={"t": {"dtype": "int64"}})

    assert_identical(read, table)
    assert read.t.encoding["dtype"] == int64
    assert {"_FillValue", "missing_value"}.isdisjoint(read.t.encoding)


@mark.parametrize("kind", ["datetime64[ns]", "timedelta64[ns]"])
@mark.parametrize("packing", [{"scale_factor": 2.0}, {"add_offset": 1.0}])
def test_packed_int64_time_storage_refuses_missing_times_without_a_marker(
    kind       : str,
    packing    : dict[str, float],
    save_group : Callable[..., Dataset],
    tmp_path   : Path
):
    """
    Asserts that a scale or offset, which would read NaT back as a valid
    time, saves nothing until the caller sets a marker.
    """
    table = Dataset({"t": ("x", asarray([0, 1, "NaT"], dtype=kind))})

    with raises(ValueError, match="'t' have no marker as int64"):
        save_group(table, encoding={"t": {"dtype": "int64"} | packing})

    assert not (tmp_path / "saved.nc").exists()


@mark.parametrize("marker", ["_FillValue", "missing_value"])
@mark.parametrize(
    ("fill", "value"),
    [
        param(0.99999999, 1.0, id="marker-rounds"),
        param(1.0, 0.99999999, id="value-rounds")
    ]
)
def test_the_saver_never_rounds_an_inherited_fill_onto_valid_data(
    fill       : float,
    marker     : str,
    save_group : Callable[..., Dataset],
    tmp_path   : Path,
    value      : float
):
    """
    Asserts that narrowing the storage type may drop a rounded marker, but
    cannot round a valid value to that marker.
    """
    table  = Dataset({"t": ("x", [0.0, value, 2.0, nan])})
    source = tmp_path / "source.nc"
    table.t.encoding.update({"_FillValue": None, marker: fill})
    table.to_netcdf(source, engine="netcdf4")

    with open_dataset(source, engine="netcdf4") as opened:
        if value != float(float32(value)):
            with raises(ValueError, match="Repacking 't'"):
                save_group(opened, encoding={"t": {"dtype": "float32"}})
            assert opened.t.encoding[marker] == fill
            return
        read = save_group(opened, encoding={"t": {"dtype": "float32"}})
        assert opened.t.encoding[marker] == fill

    assert read.t.dtype == float32
    assert_identical(read, table.astype("float32"))
    assert read.t.encoding["zlib"]


@mark.parametrize("marker", ["_FillValue", "missing_value"])
@mark.parametrize("storage", ["int16", "int64"])
def test_the_saver_keeps_a_missing_value_that_fits_the_new_integer_storage(
    marker     : str,
    save_group : Callable[..., Dataset],
    storage    : str,
    tmp_path   : Path
):
    """
    Asserts that a missing entry keeps its marker and stays missing on
    conversion to a wider or narrower integer type.
    """
    table  = Dataset({"t": ("x", [0.0, nan, 2.0])})
    source = tmp_path / "source.nc"
    table.t.encoding.update({"dtype": storage, marker: -9999})
    table.to_netcdf(source, engine="netcdf4")

    with open_dataset(source, engine="netcdf4") as opened:
        read = save_group(opened, encoding={"t": {"dtype": "int32"}})

    assert_identical(read, table)
    assert read.t.encoding["dtype"] == int32
    assert read.t.encoding[marker] == -9999


@mark.parametrize("marker", ["_FillValue", "missing_value"])
def test_the_saver_replaces_an_inherited_missing_value(
    marker     : str,
    save_group : Callable[..., Dataset],
    tmp_path   : Path
):
    """
    Asserts that either missing value setting replaces the other from the
    source file and still marks the missing entry.
    """
    table  = Dataset({"t": ("x", [0.0, nan, 2.0])})
    source = tmp_path / "source.nc"
    if marker == "_FillValue":
        table.t.encoding.update(_FillValue=None, missing_value=-1.0)
    table.to_netcdf(source, engine="netcdf4")

    with open_dataset(source, engine="netcdf4") as opened:
        read = save_group(opened, encoding={"t": {marker: -9999.0}})

    assert read.t.encoding[marker] == -9999.0
    assert {"_FillValue", "missing_value"}.intersection(read.t.encoding) == {marker}
    assert_identical(read, table)


@mark.parametrize("via_options", [False, True], ids=["stored", "options"])
@mark.parametrize("inherited", [False, True], ids=["default", "inherited"])
def test_the_saver_reads_unlimited_dimensions_from_an_iterator_once(
    inherited   : bool,
    monkeypatch : MonkeyPatch,
    tmp_path    : Path,
    via_options : bool
):
    """
    Asserts that checking chunks leaves the dimension unlimited when the
    dataset supplies its name through an iterator.
    """
    table  = Dataset({"t": ("x", arange(3))})
    writer = NetcdfWriter(path=str(tmp_path / "saved.nc"))
    if via_options:
        options = writer.options | {"unlimited_dims": (name for name in table.dims)}
        monkeypatch.setattr(NetcdfWriter, "options", options)
    else:
        table.encoding["unlimited_dims"] = iter(["x"])
    table.t.encoding["chunksizes"] = (8,)
    if inherited:
        table.t.encoding["zlib"] = True
    writer.save_data(table)

    with open_dataset(writer.path, engine="netcdf4") as read:
        assert_identical(read, table)
        assert read.encoding["unlimited_dims"] == {"x"}
        assert read.t.encoding["chunksizes"] == (8,)


def test_a_failed_save_raises_its_own_error_where_the_run_began(
    clone       : Checkout,
    graphed     : Callable[..., Graph],
    monkeypatch : MonkeyPatch
):
    """
    Asserts that a saver failing on a recorded run raises its own error
    and leaves the working directory where the run began rather than in the
    run's folder.
    """
    monkeypatch.chdir(clone.root)
    monkeypatch.setattr(NetcdfWriter, "save_data", Mock(side_effect=OSError("full")))

    with raises(OSError, match="full"):
        graphed(recorded=True).compute("table")

    assert Path.cwd() == clone.root


@mark.parametrize(
    ("owner", "declared"),
    [
        param("/", "/", id="root"),
        param("/child", "/child", id="parent"),
        param("/", "/child/leaf", id="leaf")
    ]
)
def test_the_saver_checks_inherited_dimensions_where_the_tree_defines_them(
    declared    : str,
    monkeypatch : MonkeyPatch,
    owner       : str,
    tmp_path    : Path
):
    """
    Asserts that a grandchild can keep an oversized chunk only when the
    ancestor defining its dimension writes it as unlimited.
    """
    group = "/child/leaf"
    tree  = DataTree.from_dict(
        {
            owner : Dataset(coords={"x": arange(3)}),
            group : Dataset({"t": ("x", arange(3))})
        }
    )
    source = tmp_path / "source.nc"
    tree.to_netcdf(
        source,
        encoding       = {group: {"t": {"chunksizes": (8,)}}},
        engine         = "netcdf4",
        unlimited_dims = {owner: ["x"]}
    )
    writer  = NetcdfWriter(path=str(tmp_path / "saved.nc"))
    options = writer.options | {
        "encoding"       : {group: {"t": {"zlib": False}}},
        "unlimited_dims" : {declared: iter(["x"])}
    }
    monkeypatch.setattr(NetcdfWriter, "options", options)
    opened, _ = NetcdfTreeReader(path=str(source)).load_data(DataTree)
    with opened:
        writer.save_data(opened)

    read, _ = NetcdfTreeReader(path=writer.path).load_data(DataTree)
    with read:
        assert_identical(read, tree)
        for node in read.subtree:
            expected = {"x"} if node.path == owner == declared else set()
            assert node.encoding["unlimited_dims"] == expected
        assert (read[group].t.encoding["chunksizes"] == (8,)) == (declared == owner)


def test_a_graph_reads_every_subpackage_s_steps_by_default(
    clone        : Checkout,
    pytestconfig : Config
):
    """
    Asserts that a graph built with no modules named reads the steps module
    of every subpackage holding a `steps.py`, in name order.
    """
    steps = sorted((pytestconfig.rootpath / "src/thermur").glob("*/steps.py"))

    assert Graph(checkout=clone).modules == tuple(
        f"thermur.{path.parent.name}.steps" for path in steps
    )


@mark.parametrize("marker", ["_FillValue", "missing_value"])
@mark.parametrize(
    ("values", "fill", "storage", "stored", "kept"),
    [
        param(
            [1.6, nan],
            1.0,
            "int32",
            None,
            False,
            id = "rounds-apart"
        ),
        param([1, 3], 1, "int32", [1, 3], False, id="equals-valid"),
        param(
            [2**53 + 1, 5],
            2**53,
            "int64",
            [2**53 + 1, 5],
            False,
            id = "promoted-on-read"
        ),
        param(
            [2**53 + 1, 5],
            2**53,
            "float64",
            None,
            False,
            id = "loses-precision"
        )
    ]
)
def test_the_saver_keeps_an_inherited_marker_only_while_it_marks_nothing_valid(
    fill       : float,
    kept       : bool,
    marker     : str,
    save_group : Callable[..., Dataset],
    storage    : str,
    stored     : list[float] | None,
    values     : list[float]
):
    """
    Asserts that a change of storage type keeps the source's marker where
    no valid value reaches it, drops a conflicting marker, and refuses a
    conversion that loses precision even without the marker.
    """
    table = Dataset({"t": ("x", values)})
    table.t.encoding[marker] = fill

    if stored is None:
        with raises(ValueError, match="Repacking 't'"):
            save_group(table, encoding={"t": {"dtype": storage}})
        assert table.t.encoding == {marker: fill}
        return
    read = save_group(table, encoding={"t": {"dtype": storage}})

    assert_identical(read, Dataset({"t": ("x", stored)}))
    assert read.t.encoding["dtype"] == storage
    assert (read.t.encoding.get(marker) == fill) == kept
    assert table.t.encoding == {marker: fill}


@mark.parametrize("marker", ["_FillValue", "missing_value"])
@mark.parametrize("fill", [1.0, nan], ids=["rounds-onto", "inexact"])
def test_the_saver_refuses_an_integer_type_that_leaves_missing_entries_unmarked(
    fill       : float,
    marker     : str,
    save_group : Callable[..., Dataset],
    tmp_path   : Path
):
    """
    Asserts that the saver writes nothing where a reopened variable holds
    a missing entry and its marker would equal a rounded value or would not
    survive conversion to the integer type.
    """
    table  = Dataset({"t": ("x", [1.1, 3.0, nan])})
    source = tmp_path / "source.nc"
    table.t.encoding[marker] = fill
    table.to_netcdf(source, engine="netcdf4")

    with (
        open_dataset(source, engine="netcdf4") as opened,
        raises(ValueError, match="'t' have no marker as int32")
    ):
        save_group(opened, encoding={"t": {"dtype": "int32"}})

    assert not (tmp_path / "saved.nc").exists()


@mark.parametrize("dropped", ["x", "y"], ids=["unlimited", "fixed"])
def test_the_saver_keeps_an_inherited_unlimited_dimension_only_while_it_remains(
    dropped  : str,
    tmp_path : Path
):
    """
    Asserts that a slice of a reopened dataset saves with the unlimited
    dimension it was read with only where the slice still has it.
    """
    table  = Dataset({"t": (("x", "y"), arange(6).reshape(2, 3))})
    source = tmp_path / "source.nc"
    table.to_netcdf(
        source,
        encoding       = {"t": {"zlib": True}},
        engine         = "netcdf4",
        unlimited_dims = ["x"]
    )
    writer = NetcdfWriter(path=str(tmp_path / "saved.nc"))

    with open_dataset(source, engine="netcdf4") as opened:
        writer.save_data(opened.isel({dropped: 0}))

    with open_dataset(writer.path, engine="netcdf4") as read:
        assert_identical(read, table.isel({dropped: 0}))
        assert read.encoding["unlimited_dims"] == {"x"} - {dropped}
        assert read.t.encoding["zlib"]


@mark.parametrize("index", [slice(None), slice(2)], ids=["whole", "shorter"])
@mark.parametrize(
    ("words", "storage"),
    [
        param([b"abc", b"def", b"ghi", b"jkl"], {}, id="bytes"),
        param(["ab", "dé", "gh", "jk"], {"dtype": "S1"}, id="text")
    ]
)
def test_the_saver_checks_string_chunks_against_the_character_dimension(
    index      : slice,
    save_group : Callable[..., Dataset],
    storage    : dict[str, object],
    tmp_path   : Path,
    words      : list[bytes] | list[str]
):
    """
    Asserts that strings stored as three-byte character arrays keep the
    chunk sizes they were read with, the one spanning their character
    dimension included, and lose them once a slice changes the stored shape.
    """
    table  = Dataset({"s": ("x", words)})
    source = tmp_path / "source.nc"
    table.to_netcdf(
        source,
        encoding = {"s": {"zlib": True, "chunksizes": (1, 3)} | storage},
        engine   = "netcdf4"
    )

    with open_dataset(source, engine="netcdf4") as opened:
        read = save_group(opened.isel(x=index), encoding={"s": {"complevel": 7}})

    assert_identical(read, table.isel(x=index))
    assert read.s.encoding["complevel"] == 7
    assert (read.s.encoding["chunksizes"] == (1, 3)) == (index == slice(None))


def test_a_misnamed_step_fails_before_any_run_starts(graphed: Callable[..., Graph]):
    """
    Asserts that a step the graph does not declare raises Hamilton's
    unknown-node error before the cache or the recorder starts a run, so the
    cache's last run and the record of the run before it both stand.
    """
    graph = graphed(recorded=True)
    graph.compute("table")
    standing = (
        graph.driver.cache.last_run_id,
        graph.recorder.cache.read(graph.recorder.run_id)
    )

    with raises(ValueError, match=r"Unknown nodes \[tabel\]"):
        graph.compute("tabel")

    assert standing == (
        graph.driver.cache.last_run_id,
        graph.recorder.cache.read(graph.recorder.run_id)
    )


def test_a_netcdf_result_holding_other_values_is_closed_as_it_is_refused(
    graphed     : Callable[..., Graph],
    monkeypatch : MonkeyPatch
):
    """
    Asserts that a cached NetCDF file opening on values other than the ones
    its fingerprint names is closed as the store refuses it.
    """
    graph    = graphed(modules=("common.cached",))
    original = graph.compute("netcdf_table")["netcdf_table"]
    store    = graph.driver.cache.result_store
    path     = store.path / f"{hash_value(original)}.netcdf"
    (original + 1).to_netcdf(path, engine="netcdf4")
    closed = []
    close  = Dataset.close

    def tracked(self: Dataset):
        """
        Records the file behind each dataset closed.
        """
        closed.append(Path(self.encoding["source"]))
        close(self)

    monkeypatch.setattr(Dataset, "close", tracked)
    with raises(ResultRetrievalError):
        store.get(hash_value(original))

    assert closed == [path]


def test_a_new_path_setting_computes_its_reader_again(graphed: Callable[..., Graph]):
    """
    Asserts that a node reading settings differing only in the path a field
    holds is computed again rather than read back from the cache.
    """
    for source in ("a.nc", "b.nc"):
        graph = graphed(settings=Tuned.model_construct(source=Path(source)))
        graph.compute("table")

    assert computed(graph) == {"pipeline_digest", "table"}


def test_a_record_fingerprints_by_its_fields_alone(
    checkout      : Checkout,
    fingerprinted : Callable[[object], str]
):
    """
    Asserts that a record's fingerprint holds through a read storing a
    `cached_property` beside its fields and moves with the path a field
    holds, and that a record or a component declaring no field still
    fingerprints.
    """
    checkout.manifest

    assert fingerprinted(checkout) == fingerprinted(Checkout(root=checkout.root))
    assert fingerprinted(checkout) != fingerprinted(Checkout(root=checkout.root.parent))
    assert UNHASHABLE not in {
        fingerprinted(Bare()),
        fingerprinted(type("Still", (Module,), {})())
    }


@mark.parametrize("check_same_thread", [True, False])
def test_a_freed_cache_connection_releases_the_lock_it_held(
    check_same_thread : bool,
    tmp_path          : Path
):
    """
    Asserts that a `CacheConnection` freed by a collection on another thread
    closes, releasing the lock its open transaction held, whichever thread
    check its caller passes.
    """
    database = tmp_path / "store.db"
    held     = connect(
        database,
        check_same_thread = check_same_thread,
        factory           = CacheConnection
    )
    held.execute("begin exclusive")
    cycle = [held]
    cycle.append(cycle)
    del cycle, held
    collector = Thread(target=collect)
    collector.start()
    collector.join()

    with closing(connect(database, timeout=0)) as probe:
        probe.execute("begin exclusive")


def test_a_recorded_run_keeps_its_record_beside_each_table_it_computes(
    clone   : Checkout,
    graphed : Callable[..., Graph]
):
    """
    Asserts that a recorded run stores its `Run` as the tracker's
    configuration and saves each table it computes into its own folder,
    leaving an array unsaved.
    """
    graph   = graphed(recorded=True)
    results = graph.compute("grid", "table")
    folder  = graph.recorder.run_directory
    record  = loads(graph.recorder.cache.read(graph.recorder.run_id))

    assert Run.model_validate(record["config"]) == graph.recorder.run
    assert [entry["path"] for entry in record["materialized"]] == [
        str(folder / "table.nc")
    ]
    assert folder.parent == clone.root / "data" / "runs" / "thermur"
    with open_dataset(folder / "table.nc", engine="netcdf4") as saved:
        assert_identical(saved, results["table"])


def test_a_recorded_save_never_changes_the_process_directory(
    graphed     : Callable[..., Graph],
    monkeypatch : MonkeyPatch
):
    """
    Asserts that a recorded save writes into its run's folder without
    changing the process working directory.
    """
    graph = graphed(recorded=True)
    with monkeypatch.context() as patch:
        patch.setattr("os.chdir", Mock(side_effect=AssertionError("chdir")))
        graph.compute("table")
    assert (graph.recorder.run_directory / "table.nc").is_file()


def test_a_run_leaves_no_connection_for_a_collection_on_another_thread(
    graphed: Callable[..., Graph]
):
    """
    Asserts that a collection on another thread, such as the thread a
    trial step's host callback runs on, frees a computed graph without
    an unraisable exception, the graph held in a reference cycle so that
    collection alone frees it.
    """
    graph = graphed()
    graph.compute("table")
    cycle = [graph]
    cycle.append(cycle)
    del cycle, graph
    collector = Thread(target=collect)
    collector.start()
    collector.join()


def test_a_saved_subtree_keeps_the_path_of_each_group(tmp_path: Path):
    """
    Asserts that saving a group below the root writes its descendants at the
    paths they hold in the whole tree, so an encoding keyed by such a path
    reaches its variable.
    """
    tree = DataTree.from_dict(
        {
            "/"            : Dataset(coords={"x": [1.0, 2.0]}),
            "/child"       : Dataset({"t": ("x", ones(2))}),
            "/child/grand" : Dataset({"g": ("x", zeros(2))})
        }
    )
    path = str(tmp_path / "saved.nc")
    NetcdfWriter(
        encoding = {"/child/grand": {"g": {"complevel": 9}}},
        path     = path
    ).save_data(tree["child"])
    read, _ = NetcdfTreeReader(path=path).load_data(DataTree)
    with read:
        assert read.groups == ("/", "/child", "/child/grand")
        assert read["child/grand/g"].encoding["complevel"] == 9


def test_a_tagged_handler_fingerprints_each_type_its_annotation_names():
    """
    Asserts that a handler `tagged` registers reads each member of the union
    its first parameter is annotated with, and that the fingerprint joins
    the digest the handler returns to the value's type, so two types the
    handler gives one digest still fingerprint apart.
    """

    class Left:
        """
        One type the handler reads.
        """

    class Right:
        """
        The other type the handler reads.
        """

    @tagged
    def handled(value: Left | Right, *, depth: int = 0) -> str:
        """
        Gives every value one digest.
        """
        return "digest"

    assert hash_value(Left()) == fingerprint("digest", Left())
    assert hash_value(Right()) == fingerprint("digest", Right())
    assert hash_value(Left()) != hash_value(Right())


def test_a_tree_requires_unlimited_dimensions_by_group(
    monkeypatch : MonkeyPatch,
    tmp_path    : Path
):
    """
    Asserts that a list of dimensions without a group path fails before the
    saver writes a tree with fixed dimensions.
    """
    writer  = NetcdfWriter(path=str(tmp_path / "saved.nc"))
    options = writer.options | {"unlimited_dims": ["x"]}
    monkeypatch.setattr(NetcdfWriter, "options", options)

    with raises(TypeError, match="keyed by group path"):
        writer.save_data(DataTree(Dataset(coords={"x": arange(3)})))

    assert not Path(writer.path).exists()


def test_a_value_hamilton_cannot_read_stays_unhashable(
    fingerprinted: Callable[[object], str]
):
    """
    Asserts that a value Hamilton's own default cannot read fingerprints as
    `UNHASHABLE` rather than under a type, so the cache computes the node
    returning it again on every run.
    """
    assert fingerprinted(make_dataclass("Slotted", [], slots=True)()) == UNHASHABLE


def test_a_whole_tree_writes_an_unnamed_child_with_its_parent(tmp_path: Path):
    """
    Asserts that both variables sharing the root path keep their values and
    take their own compression settings without changing the tree.
    """
    tree           = DataTree(Dataset({"p": ("x", zeros(2))}))
    child          = DataTree(Dataset({"t": ("x", ones(2))}))
    child.children = {"leaf": DataTree(Dataset({"u": ("x", arange(2))}))}
    tree.children  = {"": child}
    writer         = NetcdfWriter(
        path     = str(tmp_path / "saved.nc"),
        encoding = {"/": {"p": {"complevel": 7}}}
    )

    writer.save_data(tree)

    read, _ = NetcdfTreeReader(path=writer.path).load_data(DataTree)
    with read:
        assert read.groups == ("/", "/leaf")
        assert_identical(read.p, tree.p)
        assert_identical(read.t, child.t)
        assert_identical(read["leaf/u"], child["leaf/u"])
        assert read.p.encoding["complevel"] == 7
        assert read.t.encoding["complevel"] == 4
    assert tree.children[""] is child
    assert "t" not in tree


def test_an_unnamed_child_cannot_overwrite_a_parent_variable(tmp_path: Path):
    """
    Asserts that conflicting variables at the same path leave no file.
    """
    tree          = DataTree(Dataset({"t": ("x", zeros(2))}))
    tree.children = {"": DataTree(Dataset({"t": ("x", ones(2))}))}
    path          = tmp_path / "saved.nc"

    with raises(ValueError, match="Duplicate names"):
        NetcdfWriter(path=str(path)).save_data(tree)

    assert not path.exists()


def test_an_unrecorded_run_saves_nothing(
    clone       : Checkout,
    graphed     : Callable[..., Graph],
    monkeypatch : MonkeyPatch
):
    """
    Asserts that a graph that records nothing leaves the clone's `data/`
    untouched and saves no table into the working directory either.
    """
    monkeypatch.chdir(clone.root)
    graphed().compute("grid", "table")

    assert not (clone.root / "data").exists()
    assert not list(clone.root.rglob("*.nc"))


@mark.parametrize(
    "name",
    [
        param("", id = "empty"),
        param(".", id = "dot"),
        param("..", id = "dot-dot"),
        param("child", id = "plain")
    ]
)
def test_a_saved_child_writes_its_own_variables_alone(name: str, tmp_path: Path):
    """
    Asserts that saving a child of the root writes the child's variables
    alone, leaving out its parent's and its sibling's, whatever name the
    child takes, including names a path would read as the root itself or as
    the group above.
    """
    tree          = DataTree(Dataset({"p": ("x", zeros(2))}))
    tree.children = {
        name      : DataTree(Dataset({"t": ("x", ones(2))})),
        "sibling" : DataTree(Dataset({"s": ("x", zeros(2))}))
    }
    path = str(tmp_path / "saved.nc")
    NetcdfWriter(path=path).save_data(tree.children[name])
    read, _ = NetcdfTreeReader(path=path).load_data(DataTree)
    with read:
        assert read.groups == ("/",)
        assert list(read.data_vars) == ["t"]


@mark.parametrize("name", [param("..", id = "dot-dot"), param("child", id = "plain")])
def test_a_saved_child_its_parent_replaced_writes_its_own_values(
    name     : str,
    tmp_path : Path
):
    """
    Asserts that saving a child after its parent has replaced it with
    another child of the same name writes the saved child's values, as
    `to_netcdf` does, never the values of the child that replaced it.
    """
    saved         = DataTree(Dataset({"t": ("x", [7, 8])}))
    tree          = DataTree(Dataset(coords={"x": [1.0, 2.0]}))
    tree.children = {name: saved}
    tree[name]    = Dataset({"t": ("x", [40, 50])})
    assert saved.parent is tree
    path = str(tmp_path / "saved.nc")
    NetcdfWriter(path=path).save_data(saved)
    read, _ = NetcdfTreeReader(path=path).load_data(DataTree)
    with read:
        assert read["t"].values.tolist() == [7, 8]
        assert read["x"].values.tolist() == [1.0, 2.0]


def test_cache_connections_require_wal_and_wait_for_writers(tmp_path: Path):
    """
    Asserts that each cache connection holds its database in WAL and waits
    30 s on a writer, whatever timeout it opened with, and that a database
    refusing WAL raises.
    """
    for _ in range(2):
        with closing(
            connect(tmp_path / "cache.db", factory=CacheConnection, timeout=0)
        ) as connection:
            assert connection.execute("PRAGMA journal_mode").fetchone() == ("wal",)
            assert connection.execute("PRAGMA busy_timeout").fetchone() == (30000,)
    with raises(OperationalError, match="WAL"):
        connect(":memory:", factory=CacheConnection)


def test_compression_checks_integer_precision_after_marker_promotion(
    save_group : Callable[..., Dataset],
    tmp_path   : Path
):
    """
    Asserts that promotion to floating point cannot erase the low bit of an
    integer when an inherited marker is present.
    """
    table = Dataset({"t": ("x", [2**53 + 1])})
    table.t.encoding.update(_FillValue=-1, dtype="int64")
    target = tmp_path / "saved.nc"
    target.write_bytes(b"previous")
    with raises(ValueError, match="Repacking 't'"):
        save_group(table)
    assert target.read_bytes() == b"previous"


def test_compression_drops_inherited_decimal_precision_after_edits(
    save_group : Callable[..., Dataset],
    tmp_path   : Path
):
    """
    Asserts that the source precision cannot round a later edit.
    """
    source = tmp_path / "source.nc"
    table  = Dataset({"t": ("x", [1.125, 2.0])})
    table.t.encoding["least_significant_digit"] = 1
    table.to_netcdf(source, engine="netcdf4")
    opened      = load_dataset(source, engine="netcdf4")
    opened.t[0] = 1.123456789
    read        = save_group(opened)
    assert_identical(read, opened)
    assert "least_significant_digit" not in read.t.encoding
    assert opened.t.encoding["least_significant_digit"] == 1


def test_compression_keeps_explicit_precision_for_exact_values(
    save_group: Callable[..., Dataset]
):
    """
    Asserts that a lossless digit limit still reaches the file.
    """
    table = Dataset({"t": ("x", [1.125, 2.0])})
    read  = save_group(table, encoding={"t": {"least_significant_digit": 1}})
    assert_identical(read, table)
    assert read.t.encoding["least_significant_digit"] == 1


def test_compression_preserves_entries_masked_by_a_vector_of_missing_values(
    save_group : Callable[..., Dataset],
    tmp_path   : Path
):
    """
    Asserts that every source marker decodes to a missing entry under one
    scalar marker, without editing the source vector.
    """
    source = tmp_path / "source.nc"
    table  = Dataset({"t": ("x", asarray([1, -1, -2], dtype="int16"))})
    table.t.attrs["missing_value"] = [-1, -2]
    table.to_netcdf(source, engine="netcdf4")
    with warns(SerializationWarning, match="multiple fill values"):
        opened = load_dataset(source, engine="netcdf4")

    read = save_group(opened, encoding={"t": {"complevel": 7}})

    assert_identical(read, opened)
    assert read.t.encoding["missing_value"] == -1
    assert read.t.encoding["complevel"] == 7
    assert opened.t.encoding["missing_value"].tolist() == [-1, -2]


def test_compression_preserves_entries_masked_by_either_source_marker(
    save_group : Callable[..., Dataset],
    tmp_path   : Path
):
    """
    Asserts that a file with two distinct missing values reads back with
    both entries missing under a single fill value.
    """
    source = tmp_path / "source.nc"
    table  = Dataset({"t": ("x", [1, -1, -2, 3])})
    table.t.attrs.update(_FillValue=-1, missing_value=-2)
    table.to_netcdf(source, engine="netcdf4")
    with warns(SerializationWarning, match="multiple fill values"):
        opened = load_dataset(source, engine="netcdf4")

    read = save_group(opened, encoding={"t": {"complevel": 7}})

    assert_identical(read, Dataset({"t": ("x", [1.0, nan, nan, 3.0])}))
    assert read.t.encoding["complevel"] == 7
    assert read.t.encoding["_FillValue"] == -1
    assert "missing_value" not in read.t.encoding
    assert opened.t.encoding["missing_value"] == -2


def test_compression_preserves_unsigned_values_without_a_fill(
    save_group : Callable[..., Dataset],
    tmp_path   : Path
):
    """
    Asserts that unsigned values stored as signed integers stay unsigned.
    """
    source = tmp_path / "source.nc"
    table  = Dataset(
        {"t": ("x", asarray([-1, 0, 1], dtype="int16"), {"_Unsigned": "true"})}
    )
    table.to_netcdf(source, engine="netcdf4")
    opened = load_dataset(source, engine="netcdf4")
    read   = save_group(opened)
    assert read.t.dtype == opened.t.dtype == "uint16"
    assert_identical(read, opened)


def test_each_recorded_run_saves_its_tables_again(graphed: Callable[..., Graph]):
    """
    Asserts that a recorded run writes its tables into its own folder even
    where the cache holds every result, so no run's folder misses a table.
    """
    for _ in range(2):
        graph = graphed(recorded=True)
        graph.compute("table")

        assert (graph.recorder.run_directory / "table.nc").is_file()


@mark.parametrize(
    ("lockfile", "recomputed"),
    [
        param(None, {"pipeline_digest"}, id="unchanged"),
        param("version = 1\n", {"pipeline_digest", "table"}, id="new-lockfile")
    ]
)
def test_a_rerun_computes_again_only_what_its_inputs_change(
    clone      : Checkout,
    graphed    : Callable[..., Graph],
    lockfile   : str | None,
    recomputed : set[str]
):
    """
    Asserts that a second graph over the same clone reads each node back
    from the cache under `.cache/hamilton/`, computing again only the digest
    it reads, and that a new `uv.lock` computes again the node reading that
    digest as well. The node below it still reads its result back, since
    the table it reads comes out unchanged and a table fingerprints by its
    values.
    """
    graphed().compute("grid")
    if lockfile:
        (clone.root / "uv.lock").write_text(lockfile)
    graph = graphed()
    graph.compute("grid")

    assert computed(graph) == recomputed
    assert (clone.root / ".cache/hamilton").is_dir()


def test_each_run_of_one_graph_keeps_a_record_of_its_own(graphed: Callable[..., Graph]):
    """
    Asserts that two runs of one recorded graph each keep a record of their
    own, in a folder of their own, holding the `Run` and once each input the
    `Run` does not hold, so the second never replaces the first or lists the
    table the first saved, and the settings sit in the `Run` alone.
    """
    graph = graphed(recorded=True)
    runs  = []
    for step in ("table", "grid"):
        graph.compute(step)
        runs.append(graph.recorder.run_id)
    records = [loads(graph.recorder.cache.read(run)) for run in runs]

    assert len({record["run_dir"] for record in records}) == 2
    assert [len(record["materialized"]) for record in records] == [1, 0]
    assert [[entry["name"] for entry in record["inputs"]] for record in records] == [
        ["lock_digest"]
    ] * 2
    assert [Run.model_validate(record["config"]) for record in records] == [
        graph.recorder.run
    ] * 2


def test_each_run_records_the_lock_digest_as_it_began(
    clone   : Checkout,
    graphed : Callable[..., Graph]
):
    """
    Asserts that a run's record carries the digest of `uv.lock` as it stood
    when the run began, so a later run of the same graph records a new
    `uv.lock` rather than the first run's.
    """
    graph = graphed(recorded=True)
    graph.compute("table")
    (clone.root / "uv.lock").write_text("version = 1\n")
    graph.compute("table")
    record = loads(graph.recorder.cache.read(graph.recorder.run_id))

    assert record["config"]["lock_digest"] == clone.lock_digest


@mark.parametrize(
    "steps",
    [
        param(("jax_array", "numpy_array"), id="numpy-from-jax"),
        param(("constant", "pitch"), id="components"),
        param(("pair_list", "pair_tuple"), id="list-tuple")
    ]
)
def test_a_cached_run_returns_each_node_s_own_type(
    graphed : Callable[..., Graph],
    steps   : tuple[str, ...]
):
    """
    Asserts that two nodes returning the same contents under different types
    each read back their own type from the cache on a rerun.
    """
    made  = graphed(modules=("common.cached",)).compute(*steps)
    graph = graphed(modules=("common.cached",))
    read  = graph.compute(*steps)

    assert computed(graph) == set()
    assert {step: type(read[step]) for step in steps} == {
        step: type(made[step]) for step in steps
    }


@mark.parametrize("step", ["netcdf_table", "netcdf_tree"])
def test_a_netcdf_cached_result_reads_back_from_its_file(
    clone   : Checkout,
    graphed : Callable[..., Graph],
    step    : str
):
    """
    Asserts that a node caching its result as NetCDF reads back identical
    on a rerun, opened from the `.netcdf` file the cache stored under
    `.cache/hamilton/` rather than from a pickle of its values.
    """
    made  = graphed(modules=("common.cached",)).compute(step)[step]
    graph = graphed(modules=("common.cached",))

    with graph.compute(step)[step] as read:
        source = Path(read.encoding["source"])

        assert computed(graph) == set()
        assert_identical(read, made)
        assert (source.parent, source.suffix) == (
            clone.root / ".cache/hamilton",
            ".netcdf"
        )


def test_each_step_calling_code_reads_its_own_subpackage_s_digest(clone: Checkout):
    """
    Asserts that each step a subpackage's steps module declares reads that
    subpackage's digest, other than a step computed again on every run,
    since a fingerprint reads none of the code a step calls on its inputs.
    """
    nodes = Graph(checkout=clone).driver.graph.nodes
    steps = {
        node.name: f"{node.originating_functions[0].__module__.split(".")[1]}_digest"
        for node in nodes.values()
        if not node.user_defined and node.tags.get(cache.BEHAVIOR_KEY) != "recompute"
    }

    assert {
        name: digest
        for name, digest in steps.items()
        if digest not in nodes[name].input_types
    } == {}


def test_savers_of_one_path_hash_alike():
    """
    Asserts that two savers of one path hash alike, so a set holds them
    as one.
    """
    assert len({NetcdfWriter(path="saved.nc"), NetcdfWriter(path="saved.nc")}) == 1


def test_the_cache_keeps_nothing_of_a_saver(
    clone   : Checkout,
    graphed : Callable[..., Graph]
):
    """
    Asserts that a recorded run stores neither a result nor a metadata row
    for the saver writing its table, so the cache keeps only what nodes
    compute.
    """
    graph = graphed(recorded=True)
    graph.compute("table")
    cache = graph.driver.cache

    assert {row["node_name"] for row in cache.metadata_store.get_run(
        cache.last_run_id
    )} == {
        "pipeline_digest", "table"
    }
    assert not list((clone.root / ".cache/hamilton").glob("table_saved*"))


def test_the_recorder_writes_no_record_for_an_execution_it_never_opened(
    graphed: Callable[..., Graph]
):
    """
    Asserts that an execution failing before the recorder opens its run
    raises Hamilton's own error and writes nothing, before any run and after
    one, so the record of the run before it reads back as written.
    """
    graph  = graphed(recorded=True)
    failed = partial(graph.driver.materialize, additional_vars=["tabel"])

    with raises(ValueError, match="Unknown nodes"):
        failed()
    graph.compute("table")
    record = graph.recorder.cache.read(graph.recorder.run_id)
    with raises(ValueError, match="Unknown nodes"):
        failed()

    assert graph.recorder.cache.read(graph.recorder.run_id) == record


def test_the_saver_drops_chunks_of_the_wrong_rank_with_inherited_compression(
    save_group: Callable[..., Dataset]
):
    """
    Asserts that dropping a dimension keeps the compressor and discards the
    chunk sizes for the original dimensions.
    """
    table = Dataset({"t": (("x", "y"), arange(6).reshape(2, 3))})
    table.t.encoding.update(chunksizes=(1, 2), zlib=True)
    part = table.isel(x=0)

    read = save_group(part)

    assert_identical(read, part)
    assert read.t.encoding["zlib"]
    assert len(read.t.encoding["chunksizes"]) == 1
    assert part.t.encoding["chunksizes"] == (1, 2)


def test_the_saver_drops_foreign_storage_options_from_explicit_encodings(
    save_group: Callable[..., Dataset]
):
    """
    Asserts that a NetCDF override keeps packing and discards storage
    options from Zarr and h5netcdf, while caller keys still face validation.
    """
    table = Dataset({"t": ("x", [2.0, 4.0]), "u": ("x", [3.0, 5.0])})
    table.t.encoding.update(
        chunks       = (2,),
        compressors  = (),
        filters      = (),
        scale_factor = 0.5
    )
    table.u.encoding.update(compression="lzf", compression_opts=None)

    read = save_group(table, encoding={"t": {"complevel": 7}, "u": {"complevel": 6}})

    assert_identical(read, table)
    assert read.t.encoding["scale_factor"] == 0.5
    assert read.t.encoding["complevel"] == 7
    assert read.u.encoding["zlib"]
    assert read.u.encoding["complevel"] == 6
    assert table.t.encoding["chunks"] == (2,)
    assert "compression_opts" in table.u.encoding
    with raises(ValueError, match="unexpected encoding parameters.*chunks"):
        save_group(table, encoding={"t": {"chunks": (2,)}, "u": {"zlib": True}})


@mark.parametrize(
    ("compression", "options", "expected"),
    [
        param("gzip", 6, {"complevel": 6, "zlib": True}, id="gzip"),
        param(
            "szip",
            ("ec", 16),
            {"szip": {"coding": "ec", "pixels_per_block": 16}},
            id = "szip"
        )
    ]
)
def test_the_saver_preserves_the_filter_settings_of_an_hdf5_variable(
    compression : str,
    expected    : dict[str, object],
    options     : int | tuple[str, int],
    save_group  : Callable[..., Dataset]
):
    """
    Asserts that the gzip level or the SZIP coding and block size survive a
    change from HDF5 to netCDF4 encoding keys.
    """
    table = Dataset({"t": ("x", arange(128, dtype="int32"))})
    table.t.encoding.update(compression=compression, compression_opts=options)

    read = save_group(table)

    assert_identical(read, table)
    assert {key: read.t.encoding[key] for key in expected} == expected
    assert table.t.encoding["compression_opts"] == options


def test_the_saver_refuses_a_collision_with_both_integer_markers(
    save_group: Callable[..., Dataset]
):
    """
    Asserts that a collision with the source marker cannot hide another
    valid entry behind the NetCDF default.
    """
    table = Dataset({"t": ("x", [2.0, 2.0 * default_fillvals["i2"]])})
    table.t.encoding.update(_FillValue=1, dtype="int16")
    with raises(ValueError, match="nonconflicting _FillValue"):
        save_group(table, encoding={"t": {"scale_factor": 2.0}})


def test_the_saver_takes_its_recorder_as_its_second_positional_argument(tmp_path: Path):
    """
    Asserts that a saver given its recorder as the second positional
    argument writes into the recorder's run folder.
    """
    recorder = Mock(run_directory=tmp_path, spec=Recorder)

    assert NetcdfWriter("saved.nc", recorder).save_data(
        Dataset({"t": ("x", ones(3))})
    ) == {"path": str(tmp_path / "saved.nc")}


@mark.parametrize("damage", ["truncated", "wrong", "netcdf"])
def test_a_corrupt_result_is_recomputed_and_repaired(
    damage  : str,
    graphed : Callable[..., Graph]
):
    """
    Asserts that a truncated pickle, a readable pickle of another value,
    and a broken file behind a valid NetCDF loader are each computed again
    and repaired.
    """
    step     = "netcdf_table" if damage == "netcdf" else "pair_list"
    graph    = graphed(modules=("common.cached",))
    original = graph.compute(step)[step]
    path     = graph.driver.cache.result_store.path / hash_value(original)
    if damage == "netcdf":
        path = path.with_suffix(".netcdf")
    path.write_bytes(dumps([3, 4]) if damage == "wrong" else b"cut")
    for expected in ({step}, set()):
        restored = graph.compute(step)[step]
        assert computed(graph) == expected
        if damage == "netcdf":
            with restored:
                assert_identical(restored, original)
        else:
            assert restored == original
