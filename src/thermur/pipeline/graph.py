"""
Holds `Graph`, which runs the Hamilton steps of every subpackage over
one `Settings` through a driver whose cache keeps each result under
`.cache/hamilton/`, each connection to its store a `CacheConnection`, beside
`Recorder`, which records each run of a recorded graph under `data/runs/`,
and the NetCDF adapters, `NetcdfWriter` saving each table a run computes
and `NetcdfReader` and `NetcdfTreeReader` opening one. The module registers
the adapters with Hamilton as it runs, and a fingerprint reading the type
and the values of each array, xarray object, record, component, and path. It
runs once a line first reads a name it defines.
"""

from collections.abc import Callable, Hashable, Mapping, Sequence, Set
from dataclasses     import dataclass, field
from decimal         import Decimal
from equinox         import Module
from functools       import cached_property, wraps
from hamilton        import registry
from hamilton.caching.adapter import HamiltonCacheAdapter
from hamilton.caching.fingerprinting import (
    UNHASHABLE,
    hash_bytes,
    hash_mapping,
    hash_primitive,
    hash_sequence,
    hash_set,
    hash_value
)
from hamilton.caching.stores.base   import ResultRetrievalError, StoredResult
from hamilton.caching.stores.file   import FileResultStore
from hamilton.caching.stores.sqlite import SQLiteMetadataStore
from hamilton.driver                import Builder, Driver
from hamilton.io.data_adapters      import DataLoader, DataSaver
from hamilton.io.materialization    import to
from hamilton.node import Node
from hamilton.plugins.h_experiments      import ExperimentTracker
from hamilton.plugins.h_experiments.hook import NodeMaterializer
from importlib import import_module
from jax       import Array
from numpy     import asarray, generic, ndarray
from pathlib   import Path, PurePath
from pydantic  import AnyUrl, BaseModel, Field
from sqlite3   import Connection, OperationalError
from uuid      import UUID
from xarray    import DataArray, DataTree, Dataset, open_dataset, open_datatree

from thermur.pipeline.files    import FILTERS, compressed, staged
from thermur.pipeline.schemas  import Run, Subpackage
from thermur.pipeline.settings import Settings
from thermur.repo.checkout     import Checkout


class Cache(HamiltonCacheAdapter):
    """
    Defers Hamilton's metadata writes until its post-node hook has saved the
    result, including the file behind a NetCDF loader.
    """

    def __init__(self, path: Path):
        """
        Keeps metadata and results under `path`, caching nothing of a data
        saver, with no metadata pending.
        """
        super().__init__(
            default_saver_behavior = "disable",
            metadata_store         = SQLiteMetadataStore(
                path,
                connection_kwargs = {"factory": CacheConnection}
            ),
            result_store = Results(path),
            path         = path
        )
        self.pending: dict[tuple[str, str, str | None], tuple[str, str]] = {}

    def _set_stored_metadata(
        self,
        *,
        cache_key    : str,
        data_version : str,
        node_name    : str,
        run_id       : str,
        task_id      : str | None = None
    ):
        """
        Keeps only newly computed nodes pending. A hit needs no new row.
        """
        self.pending[run_id, node_name, task_id] = cache_key, data_version

    def post_node_execute(
        self,
        *,
        node_    : Node,
        run_id   : str,
        success  : bool       = True,
        task_id  : str | None = None,
        **kwargs : object
    ):
        """
        Drops pending metadata on failure, including a failed result write.
        """
        pending = self.pending.pop((run_id, node_.name, task_id), None)
        super().post_node_execute(
            node_   = node_,
            run_id  = run_id,
            success = success,
            task_id = task_id,
            **kwargs
        )
        if success and pending is not None:
            super()._set_stored_metadata(run_id, node_.name, *pending, task_id=task_id)


class CacheConnection(Connection):
    """
    A connection to the cache's SQLite store that closes itself once freed,
    on whichever thread frees it.

    Hamilton's store keeps one connection per thread and, once deleted,
    closes only the connection of the thread deleting it. A collection
    deleting the store on another thread therefore frees this thread's
    connection, which closes here rather than raising `ResourceWarning`.
    A connection sits in a reference cycle with its statement cache, so
    whichever thread runs a collection frees and closes it, and each one
    opens with `check_same_thread=False` whatever its caller passes.
    """

    opened = False
    """
    Whether `Connection.__init__` opened the database, which a failed open
    leaves false.
    """

    def __del__(self):
        """
        Closes the connection as it is freed, unless it never opened.
        """
        if self.opened:
            self.close()

    def __init__(self, *args: object, **kwargs: object):
        """
        Opens the connection `sqlite3.connect` describes with `args` and
        `kwargs`, its thread check off.
        """
        super().__init__(*args, **kwargs | {"check_same_thread": False})
        self.opened = True
        self.execute("PRAGMA busy_timeout = 30000")
        mode, = self.execute("PRAGMA journal_mode = WAL").fetchone()
        if mode != "wal":
            self.close()
            raise OperationalError(f"Hamilton requires WAL, SQLite selected {mode}")


class Recorder(ExperimentTracker):
    """
    The experiment tracker Hamilton ships, recording a `Run` for each
    execution of the graph in place of the configuration it records, in the
    `thermur` experiment.

    Each run has a folder of its own. Its savers resolve paths against that
    folder without changing the process working directory.
    """

    def __init__(self, checkout: Checkout, settings: Settings):
        """
        Keeps the `checkout` whose `data/runs/` holds each record and the
        `settings` each execution of the graph records, with no run open.
        """
        self.checkout = checkout
        self.opened   = False
        self.settings = settings

    def run_after_graph_execution(self, **kwargs: object):
        """
        Writes the record of the run `run_before_graph_execution` opened,
        and nothing for an execution that failed before its run opened.

        Hamilton calls this after every execution, a failed one included,
        where the tracker alone raises `AttributeError` before its first
        run and afterward writes the previous run's record again under that
        run's identifier.
        """
        if self.opened:
            self.opened = False
            super().run_after_graph_execution(**kwargs)

    def run_after_node_execution(
        self,
        *,
        node_kwargs : dict,
        node_tags   : dict,
        result      : dict | None,
        success     : bool,
        **kwargs    : object
    ):
        """
        Records only successful saves, using the writer's absolute path.
        """
        if success and node_tags.get("hamilton.data_saver"):
            self.materializers.append(
                NodeMaterializer(
                    source_nodes = list(node_kwargs),
                    data_saver   = node_tags["hamilton.data_saver.classname"],
                    path         = result["path"],
                    sink         = node_tags["hamilton.data_saver.sink"]
                )
            )

    def run_before_graph_execution(self, **kwargs: object):
        """
        Opens a run of its own under the clone's `data/runs/` for each
        execution of the graph, since the tracker fixes its identifier and
        its folder when built, and stores the `Run` read from the clone at
        that moment as the configuration the tracker writes before recording
        the execution's inputs.

        The `Run` holds the settings in full, so the inputs leave out
        `settings`, which the tracker would write as the text `str` gives.
        """
        super().__init__(
            base_directory  = str(self.checkout.root / "data" / "runs"),
            experiment_name = "thermur"
        )
        self.run    = Run.from_checkout(self.checkout, self.settings)
        self.config = self.run.model_dump(mode="json")
        super().run_before_graph_execution(**kwargs)
        self.inputs = [entry for entry in self.inputs if entry.name != "settings"]
        self.opened = True

    def run_before_node_execution(self, **kwargs: object):
        """
        Leaves the working directory untouched. The writer knows its run.
        """


@dataclass(frozen=True)
class NetcdfFile:
    """
    A NetCDF-4 file at `path`, which Hamilton's savers and loaders reach
    under the one name `to`, `from_`, and the `format` of `@cache` read.
    """

    path: str
    """
    The file, relative to the run's directory for a recorded save.
    """

    def __init_subclass__(cls, **kwargs: object):
        """
        Registers each adapter on the file with Hamilton as its class is
        defined, under the `name` the adapters share.
        """
        super().__init_subclass__(**kwargs)
        registry.register_adapter(cls)

    @property
    def options(self) -> dict[str, object]:
        """
        Names netCDF4 as the engine each adapter opens and writes the
        file through, keeping each complex variable complex, which netCDF4
        otherwise reads back as the compound type of its real and imaginary
        parts.
        """
        return {"auto_complex": True, "engine": "netcdf4"}

    @classmethod
    def name(cls) -> str:
        """
        Names the adapter as `to`, `from_`, and `@cache` read it.
        """
        return "netcdf"


class Results(FileResultStore):
    """
    Publishes complete Hamilton results and rejects entries that cannot be
    loaded or no longer match their content fingerprint.
    """

    @staticmethod
    def _write_result(file_path: Path, stored_result: StoredResult):
        """
        Saves any backing NetCDF file before publishing the loader.
        """
        with staged(file_path) as path:
            path.write_bytes(stored_result.save())

    def get(self, data_version: str) -> object:
        """
        Signals a miss through Hamilton's retrieval error so the node runs
        again and replaces the broken entry.
        """
        value = None
        try:
            value = super().get(data_version)
            if hash_value(value) != data_version:
                raise ValueError("Cached result differs from its fingerprint")
            return value
        except Exception as error:
            if isinstance(value, (Dataset, DataTree)):
                value.close()
            raise ResultRetrievalError(data_version) from error


class Graph(BaseModel, extra="forbid", frozen=True, use_attribute_docstrings=True):
    """
    The Hamilton steps every subpackage declares, the settings they read,
    and the clone their cache and their run record sit in.

    Hamilton calls each step a node and runs a node only once the nodes
    named by its parameters have run. A node reads the settings as
    `settings`, the digest of `uv.lock` as `lock_digest`, and the digest of
    a subpackage's source, beside every module of the package it imports, as
    `<subpackage>_digest`.

    The cache keeps each result under a key hashed from the node's own
    source and the fingerprint of each input, so a rerun computes only the
    nodes whose source or inputs changed. A fingerprint reads a value's
    fields and none of its code, so each step calling code, short of one
    computed again on every run, reads its own subpackage's digest and is
    computed again once any code it reaches changes, in whichever subpackage
    that code sits.
    """

    checkout: Checkout = Field(default_factory=Checkout.installed)
    """
    The clone the package was installed from, under which the cache and
    each run's record sit.
    """

    modules: tuple[str, ...] = Field(
        default_factory = lambda: tuple(
            subpackage.steps for subpackage in Subpackage.listed() if subpackage.steps
        )
    )
    """
    The dotted name of each module of steps, every subpackage's `steps`
    module by default.
    """

    recorded: bool = False
    """
    Whether each run records its `Run` under `data/runs/` and saves there
    every table it computes.
    """

    settings: Settings = Field(default_factory=Settings)
    """
    The settings every node reads.
    """

    @cached_property
    def driver(self) -> Driver:
        """
        Builds the Hamilton driver over the steps `modules` declares, with
        its cache under `.cache/hamilton/`, whose SQLite store opens each
        connection as a `CacheConnection`, and the `recorder` where the
        graph records its runs.

        The cache runs every saver on every run and stores nothing of it, so
        a recorded run writes each table it saves into its own folder.
        """
        return (
            Builder().with_modules(*map(import_module, self.modules))
                     .with_adapters(
                         Cache(self.checkout.root / ".cache" / "hamilton"),
                         *[self.recorder] if self.recorded else []
                     )
                     .build()
        )

    @cached_property
    def recorder(self) -> Recorder:
        """
        Builds the tracker recording each run of this graph under the
        clone's `data/runs/`.
        """
        return Recorder(self.checkout, self.settings)

    @cached_property
    def tables(self) -> set[str]:
        """
        Names each node returning a type `NetcdfWriter` writes.
        """
        return {
            node.name
            for node in self.driver.list_available_variables()
            if NetcdfWriter.applies_to(node.type)
        }

    def compute(self, *steps: str) -> dict[str, object]:
        """
        Computes the nodes `steps` names and whatever they read, saving
        each table among them into the run's folder where the graph records
        its runs.

        Returns:
            Each result under the name of the node that computed it.

        Raises:
            ValueError: Where `steps` names no node, or a node the graph
                        does not declare, before the cache or the recorder
                        starts a run.
        """
        if not steps:
            raise ValueError("Name at least one step to compute")

        arguments = {
            "additional_vars" : list(steps),
            "inputs"          : {
                "lock_digest" : self.checkout.lock_digest,
                "settings"    : self.settings
            }
        }
        savers = [
            to.netcdf(
                dependencies = [step],
                id           = f"{step}_saved",
                path         = f"{step}.nc",
                recorder     = self.recorder
            )
            for step in steps
            if self.recorded and step in self.tables
        ]
        self.driver.validate_materialization(*savers, **arguments)
        _, results = self.driver.materialize(*savers, **arguments)

        return results


class NetcdfReader(NetcdfFile, DataLoader):
    """
    The loader opening the file at `path` as a `Dataset` through netCDF4.
    """

    @classmethod
    def applicable_types(cls) -> list[type]:
        """
        Lists the type the loader opens.
        """
        return [Dataset]

    def load_data(self, type_: type) -> tuple[Dataset, dict[str, str]]:
        """
        Opens the file at `path`, reading no values until a caller reads
        them.

        Returns:
            The dataset beside its `path` as the loader's metadata, in
            place of the `get_file_metadata` result Hamilton's own loaders
            return, which calls the deprecated `datetime.utcnow`.
        """
        return open_dataset(self.path, **self.options), {"path": self.path}


class NetcdfTreeReader(NetcdfFile, DataLoader):
    """
    The loader opening the file at `path` as a `DataTree` through netCDF4.

    Hamilton's cache opens a stored result through the loader it pickled
    beside it, calling `load_data` with no type, so each loader opens the
    one type its class lists.
    """

    @classmethod
    def applicable_types(cls) -> list[type]:
        """
        Lists the type the loader opens.
        """
        return [DataTree]

    def load_data(self, type_: type) -> tuple[DataTree, dict[str, str]]:
        """
        Opens the file at `path`, reading no values until a caller reads
        them.

        Returns:
            The tree beside its `path` as the loader's metadata.
        """
        return open_datatree(self.path, **self.options), {"path": self.path}


@dataclass(frozen=True)
class NetcdfWriter(NetcdfFile, DataSaver):
    """
    The saver writing a `Dataset` or a `DataTree` into the file at `path`
    through netCDF4.
    """

    encoding: Mapping[Hashable, Mapping[Hashable, object]] = field(
        default_factory = dict,
        hash            = False,
        kw_only         = True
    )
    """
    The encoding the caller sets on any variable, keyed as `to_netcdf` reads
    it, by variable name for a `Dataset` and by group path, then variable
    name, for a `DataTree`, given by keyword alone and left out of the hash.
    """

    recorder: Recorder | None = None
    """
    The run owning this save, absent for cache entries and standalone saves.
    """

    @classmethod
    def applicable_types(cls) -> list[type]:
        """
        Lists the types the saver writes.
        """
        return [Dataset, DataTree]

    def encoded(
        self,
        data           : Dataset | DataTree,
        options        : Mapping[Hashable, Mapping[Hashable, object]] = frozendict(),
        unlimited_dims : object = None
    ) -> tuple[Dataset | DataTree, dict[Hashable, object]]:
        """
        Copies `data` with compression defaults for each data variable and
        builds the explicit encoding mapping `to_netcdf` validates. The
        writer's `encoding` overrides the encoding in its file options key
        by key, and both take precedence over the defaults.

        Variables named in either explicit encoding stay in the returned
        encoding mapping so `to_netcdf` validates every caller key and keeps
        explicit chunk sizes even after a slice changes a variable's shape,
        while read-only source metadata and stale source chunk sizes are
        pruned before merging.

        A tree is copied from `data` itself, beside the coordinates it
        inherits, and hung below empty ancestors carrying the names of
        its own, so each group keeps the path it has in `data`. The values
        come from `data` even where its parent has since replaced it with
        another child of the same name, because `xarray` leaves a replaced
        child linked to its old parent. Each group holds only the variables
        `to_netcdf` writes there, which are its own, plus the coordinates
        it inherits at the top of `data` alone, so an encoding set for one
        group leaves the coordinates of every other group as they were.

        Returns:
            The copy `save_data` writes, leaving the encoding of `data` as
            it was, beside the explicit encoding mapping `to_netcdf` takes.

        Raises:
            ValueError: Where either encoding names a group that `data`
                        lacks or a variable that the group does not write.
        """
        if isinstance(data, DataTree):
            copy = above = data.copy()
            for node in (data, *data.parents)[:-1]:
                ancestor          = DataTree()
                ancestor.children = {node.name: above}
                above             = ancestor
            groups = {
                node.path: node.to_dataset(inherit=node is copy)
                for node in copy.subtree
            }
            overrides     = self.encoding
            unlimited_map = (
                unlimited_dims if isinstance(unlimited_dims, Mapping) else {}
            )
        else:
            copy, overrides = data.copy(), {"/": self.encoding}
            options         = {"/": options}
            groups          = {"/": copy}
            unlimited_map   = {
                "/": (
                    copy.encoding.get("unlimited_dims")
                    if unlimited_dims is None
                    else unlimited_dims
                )
            }
        if missing := (options.keys() | overrides.keys()) - groups.keys():
            raise ValueError(f"No group in the data at {sorted(missing)}")

        explicit: dict[Hashable, dict[Hashable, dict[str, object]]] = {}
        for path, group in groups.items():
            base     = options.get(path, {})
            encoding = overrides.get(path, {})
            if missing := (base.keys() | encoding.keys()) - group.variables.keys():
                raise ValueError(f"No variable in {path} named {sorted(missing)}")
            raw_unlimited = unlimited_map.get(path)
            unlimited     = (
                {raw_unlimited}
                if isinstance(raw_unlimited, str)
                else set(raw_unlimited or ())
            )
            group_explicit: dict[Hashable, dict[str, object]] = {}
            for name, variable in group.variables.items():
                if name not in base and name not in encoding:
                    variable.encoding = compressed(
                        variable.encoding,
                        default = name in group.data_vars
                    )
                    continue
                merged = dict(base.get(name, {}))
                if override := encoding.get(name):
                    dropped: set[str] = set()
                    if override.get("contiguous"):
                        dropped |= FILTERS | {
                            "chunksizes", "complevel", "fletcher32", "shuffle"
                        }
                    else:
                        if not FILTERS.isdisjoint(override):
                            dropped |= FILTERS
                        if (
                            any(override.get(key) for key in FILTERS)
                            or override.get("chunksizes") is not None
                            or override.get("fletcher32")
                        ):
                            dropped.add("contiguous")
                    merged = {
                        **{
                            key: value
                            for key, value in merged.items()
                            if key not in dropped
                        },
                        **override
                    }
                source = {
                    key: value
                    for key, value in variable.encoding.items()
                    if key not in {
                        "coordinates", "original_shape", "preferred_chunks", "source"
                    }
                }
                if (chunksizes := source.get("chunksizes")) is not None:
                    changed_shape = (
                        "original_shape" in variable.encoding
                        and variable.encoding["original_shape"] != variable.shape
                    )
                    too_big = (
                        len(chunksizes) != variable.ndim
                        or any(
                            size > length and dim not in unlimited
                            for size, length, dim in zip(
                                chunksizes,
                                variable.shape,
                                variable.dims,
                                strict = True
                            )
                        )
                    )
                    if changed_shape or too_big:
                        del source["chunksizes"]
                group_explicit[name] = compressed(
                    source,
                    merged,
                    default = name in group.data_vars
                )
            if group_explicit:
                explicit[path] = group_explicit
        return copy, explicit if isinstance(data, DataTree) else explicit.get("/", {})

    def save_data(self, data: Dataset | DataTree) -> dict[str, str]:
        """
        Writes `data` into the file at `path`, each data variable encoded as
        `encoded` gives.

        Returns:
            The `path` the experiment tracker records, in place of the
            `get_file_metadata` result Hamilton's own savers return, which
            calls the deprecated `datetime.utcnow`.
        """
        path = (
            Path(self.path)
            if self.recorder is None
            else self.recorder.run_directory / self.path
        )
        options  = dict(self.options)
        encoding = options.pop("encoding", None) or {}
        with staged(path) as temporary:
            prepared, explicit = self.encoded(
                data,
                encoding,
                options.get("unlimited_dims")
            )
            prepared.to_netcdf(temporary, encoding=explicit, **options)
        return {"path": str(path)}


def fingerprint(digest: str, value: object) -> str:
    """
    Hashes `digest` beside the module and the qualified name of `value`'s
    type, so two values of different types never share a fingerprint.

    Hamilton's file store keeps one stored result per fingerprint, so
    a value sharing its fingerprint with a value of another type would
    come back from the cache as that other value. The hash goes through
    `hash_primitive`, which dispatches on no type and so reaches none of the
    registrations below.
    """
    kind = type(value)
    return hash_primitive((kind.__module__, kind.__qualname__, digest))


def tagged(handler: Callable[..., str]) -> Callable[..., str]:
    """
    Registers `handler` with `hash_value` for each type the annotation
    of its first parameter names, through a wrapper passing the digest it
    returns to `fingerprint` beside the value it read.

    The wrapper carries the handler's annotations, which `functools.wraps`
    copies, so `hash_value.register` reads a union there as one registration
    per member.
    """

    @wraps(handler)
    def fingerprinted(value: object, *, depth: int = 0) -> str:
        """
        Fingerprints `value` by its type and the digest `handler` returns
        for it.
        """
        return fingerprint(handler(value, depth=depth), value)

    return hash_value.register(fingerprinted)


@tagged
def fingerprint_array(array: Array | generic | ndarray, *, depth: int = 0) -> str:
    """
    Hashes a NumPy or a JAX array, or a NumPy scalar, by its shape, its
    dtype, and its values, where Hamilton reads a NumPy array's bytes alone,
    which every array of zeros spanning as many bytes shares whatever its
    shape or dtype, and gives a JAX array and a NumPy integer or boolean the
    one fingerprint it gives an object it cannot read.
    """
    values = asarray(array)
    return hash_value(
        (values.shape, values.dtype.str, values.tobytes()),
        depth = depth + 1
    )


@tagged
def fingerprint_bytes(data: bytes, *, depth: int = 0) -> str:
    """
    Hashes bytes as Hamilton hashes them, which Hamilton alone gives
    `b"1.0"` and the number `1.0` alike before the type joins the digest.
    """
    return hash_bytes(data)


@tagged
def fingerprint_collection(
    collection : Mapping | Sequence | Set,
    *,
    depth      : int = 0
) -> str:
    """
    Hashes a mapping, a sequence, or a set by its items, which Hamilton
    alone gives a list and a tuple, or a set and a `frozenset`, holding the
    same items alike before the type joins the digest.
    """
    match collection:
        case Mapping() : return hash_mapping(collection, depth=depth)
        case Set()     : return hash_set(collection, depth=depth)
        case _         : return hash_sequence(collection, depth=depth)


@tagged
def fingerprint_dataset(data: DataArray | Dataset, *, depth: int = 0) -> str:
    """
    Hashes a `DataArray` or a `Dataset` by every variable's name,
    dimensions, attributes, and values, which `to_dict` lays out as a
    mapping holding each variable's values as an array, where Hamilton reads
    a `Dataset`'s data variable names alone and nothing of a `DataArray`.
    """
    return hash_value(data.to_dict(data="array"), depth=depth + 1)


@tagged
def fingerprint_module(module: Module, *, depth: int = 0) -> str:
    """
    Hashes an `equinox.Module` by the value of each of its fields, where
    Hamilton reads the fields alone, which two components declaring the
    same parameters share, and gives a component declaring none the one
    fingerprint it gives an object it cannot read.
    """
    return hash_value(vars(module), depth=depth + 1)


@hash_value.register(object)
def fingerprint_object(value: object, *, depth: int = 0) -> str:
    """
    Fingerprints any value no other registration reads by its type and
    the hash Hamilton's own default takes of it, which reads the value's
    `__dict__` or its text, so two classes holding the same fields
    fingerprint apart.

    A value Hamilton's default cannot read keeps `UNHASHABLE`, which the
    cache reads as a result to compute again on every run.
    """
    digest = hash_value.__wrapped__(value, depth=depth)
    return digest if digest == UNHASHABLE else fingerprint(digest, value)


@tagged
def fingerprint_record(record: BaseModel, *, depth: int = 0) -> str:
    """
    Hashes a Pydantic record by the value of each field its class declares,
    where Hamilton reads the record's `__dict__`, which holds nothing for a
    record declaring no field and holds each `cached_property` once read.
    """
    return hash_value(record.model_dump(), depth=depth + 1)


@tagged
def fingerprint_text(
    value : AnyUrl | bool | complex | Decimal | float | int | PurePath | str | UUID,
    *,
    depth : int = 0
) -> str:
    """
    Hashes a number, a string, a path, a `UUID`, or a URL by the text `str`
    writes for it, which holds the whole value.

    Hamilton reads the text of a `bool`, an `int`, a `float`, or a `str`
    without its type, so `1` and `"1"` share a fingerprint there, as do an
    `IntEnum` member and its value. It gives each other value here the one
    fingerprint it gives an object it cannot read, since it reads a value's
    text only where the value's `__module__` names a module built into the
    interpreter, and a complex number carries no `__module__` at all.
    """
    return hash_primitive(value)


@tagged
def fingerprint_tree(tree: DataTree, *, depth: int = 0) -> str:
    """
    Hashes a `DataTree` by the `Dataset` at each of its paths, where
    Hamilton reads the names of the tree's variables and children alone.
    """
    return hash_value(tree.to_dict(), depth=depth + 1)
