"""
Publishes completed files beside their temporary copies, and gives the
encoding each NetCDF-4 file is written with.
"""

from collections.abc import Hashable, Iterable, Iterator, Mapping
from contextlib      import contextmanager
from numpy           import asarray, dtype, isnan
from pathlib         import Path
from tempfile        import TemporaryDirectory
from xarray          import DataTree, Dataset, Variable
from xarray.backends.common import ensure_dtype_not_object
from xarray.coding.strings  import CharacterArrayCoder, EncodedStringCoder
from xarray.conventions     import encode_cf_variable

FILTERS = frozenset({"blosc", "bzip2", "compression", "szip", "zlib", "zstd"})
"""
The netCDF4 encoding keys that select a compression filter.
"""

FILTER_OPTIONS = frozenset({"blosc_shuffle", "szip_coding", "szip_pixels_per_block"})
"""
Options specific to Blosc and SZIP.
"""

type UnlimitedDimensions = Iterable[Hashable] | Mapping[str, Iterable[Hashable]]


def compatible_markers(
    encoding : dict[str, object],
    markers  : dict[str, object],
    name     : Hashable,
    variable : Variable
) -> bool:
    """
    Checks that each marker fits the storage type and marks only missing
    entries after xarray packs and rounds the values.
    """
    try:
        values = asarray(list(markers.values())).astype(
            encoding["dtype"],
            casting = "same_value"
        )
    except ValueError:
        return False
    if isnan(values).all():
        return True
    candidate          = variable.copy(deep=False)
    candidate.encoding = encoding | markers
    stored             = encode_cf_variable(candidate, name=name)
    return variable.isnull().equals(stored == stored.attrs[next(iter(markers))])


def compressed(
    encoding : Mapping[str, object],
    override : Mapping[str, object] = frozendict(),
    *,
    default  : bool = True
) -> dict[str, object]:
    """
    Lays the caller's `override` over a variable's own `encoding`, keeping
    the variable's packing and any compression filter it turns on. Where
    neither sets a filter, `default` gives the variable zlib at level 4 with
    a byte shuffle. A bare `zlib=False` disables compression, while the same
    flag beside a file's layout describes how it was stored.

    An override naming any filter, even to turn it off, replaces the filter
    the variable carries. A contiguous override drops the chunking and the
    filters, which netCDF4 applies only to chunked variables, and any other
    override drops the contiguous layout an uncompressed file records.

    Returns:
        The encoding `to_netcdf` reads for the variable.
    """
    active   = any(encoding.get(key) for key in FILTERS)
    disabled = (
        encoding.get("zlib")     is False
        and "source"         not in encoding
        and "original_shape" not in encoding
        and not ("contiguous" in encoding and encoding.get("complevel") == 0)
    )
    dropped = {"contiguous"}
    if not active:
        dropped |= FILTERS | FILTER_OPTIONS | {"complevel", "shuffle"}
    kept = {key: value for key, value in encoding.items() if key not in dropped}
    if not active and FILTERS.isdisjoint(override):
        if disabled:
            kept["zlib"] = False
        elif default:
            kept |= {"complevel": 4, "shuffle": True, "zlib": True}
    return merged_encoding(kept, override)


def dimension_names(names: Iterable[Hashable] | None) -> tuple[Hashable, ...]:
    """
    Materializes the dimensions once for chunk validation and writing. A
    string names one dimension.
    """
    if names is None:
        return ()
    return (names,) if isinstance(names, str) else tuple(names)


def merge_unnamed_groups(tree: DataTree):
    """
    Combines groups that netCDF4 writes at the same path, starting with the
    deepest, so that each path has one set of encoding options.

    Raises:
        ValueError: Two variables or groups would share a name.
    """
    for node in reversed(tuple(tree.subtree)):
        if "" not in node.children:
            continue
        child       = node.children[""]
        parent_data = node.to_dataset(inherit=False)
        child_data  = child.to_dataset(inherit=False)
        if (
            parent_data.variables.keys() & child_data.variables.keys()
            or node.children.keys() & child.children.keys()
        ):
            raise ValueError(f"Duplicate names in the NetCDF group at {node.path}")
        child.orphan()
        node.dataset = parent_data.merge(
            child_data,
            combine_attrs = "no_conflicts",
            compat        = "identical",
            join          = "exact"
        )
        node.children = {**node.children, **child.children}


def merged_encoding(
    base     : Mapping[str, object],
    override : Mapping[str, object]
) -> dict[str, object]:
    """
    Replaces conflicting settings together. A zero SZIP level disables
    zlib, and the Blosc shuffle and level belong to its own compressor. An
    explicit missing value also suppresses xarray's default fill.
    """
    if not override:
        return dict(base)
    dropped = set()
    if override.get("contiguous"):
        dropped |= FILTERS | FILTER_OPTIONS | {
            "chunksizes", "complevel", "fletcher32", "shuffle"
        }
    else:
        if not FILTERS.isdisjoint(override):
            dropped |= FILTERS | FILTER_OPTIONS
            if base.get("szip") or base.get("blosc"):
                dropped |= {"complevel", "shuffle"}
        if (
            any(override.get(key) for key in FILTERS)
            or override.get("chunksizes") is not None
            or override.get("fletcher32")
        ):
            dropped.add("contiguous")
    merged = {key: value for key, value in base.items() if key not in dropped}
    if "_FillValue" in override:
        merged.pop("missing_value", None)
    elif "missing_value" in override:
        merged["_FillValue"] = None
    return {**merged, **override}


def set_unlimited_dimensions(
    data      : Dataset | DataTree,
    requested : UnlimitedDimensions | None,
    *,
    write_inherited_coords: bool = False
):
    """
    Keeps a dataset's stored unlimited dimensions while they still exist.
    A tree inherits the layout from the group defining each dimension.
    Pass inherited dimensions only to groups that use them, since an unused
    unlimited dimension would be declared again in that group.

    Raises:
        TypeError: A tree needs unlimited dimensions keyed by group path.
    """
    if isinstance(data, Dataset):
        if requested is not None:
            data.encoding["unlimited_dims"] = dimension_names(requested)
        else:
            data.encoding["unlimited_dims"] = tuple(
                name for name in dimension_names(data.encoding.get("unlimited_dims"))
                if name in data.sizes
            )
        return

    if requested is None:
        requested = {}
    if not isinstance(requested, Mapping):
        raise TypeError("A tree needs unlimited dimensions keyed by group path.")
    visible = {}
    defined = {}
    for node in data.subtree:
        inherited = defined[node.parent.path] if node is not data else frozenset()
        unlimited = visible[node.parent.path] if node is not data else frozenset()
        sizes = node.to_dataset(inherit=write_inherited_coords or node is data).sizes
        local = sizes.keys() & dimension_names(requested.get(node.path))
        defined[node.path]              = inherited.union(sizes)
        visible[node.path]              = unlimited.union(local - inherited)
        node.encoding["unlimited_dims"] = visible[node.path].intersection(sizes)


def source_encoding(
    name      : Hashable,
    override  : Mapping[str, object],
    unlimited : frozenset[Hashable],
    variable  : Variable
) -> dict[str, object]:
    """
    Keeps source settings compatible with the destination. A new storage
    type can turn a valid number into a missing value if it rounds to the
    source marker. Compare the mask after xarray's packing and conversion
    before reusing that marker.

    Raises:
        ValueError: Integer storage would lose a missing entry.
    """
    source = variable.encoding.copy()
    if "dtype" in override and {"_FillValue", "missing_value"}.isdisjoint(override):
        target = dtype(override["dtype"])
        if target.kind in "iuf":
            markers = {
                key: source.pop(key)
                for key in ("_FillValue", "missing_value")
                if source.get(key) is not None
            }
            if (
                markers
                and compatible_markers(
                    encoding = source | override,
                    markers  = markers,
                    name     = name,
                    variable = variable
                )
            ):
                source.update(markers)
            elif target.kind in "iu" and variable.isnull().any():
                raise ValueError(
                    f"The missing entries of {name!r} have no marker as {target}. "
                    "Set an explicit _FillValue or missing_value."
                )

    if (chunks := source.get("chunksizes")) is not None:
        stored = variable
        if variable.dtype.kind in "OSTU":
            candidate          = variable.copy(deep=False)
            candidate.encoding = merged_encoding(source, override)
            stored             = encode_cf_variable(
                ensure_dtype_not_object(
                    encode_cf_variable(candidate, name=name),
                    name = name
                ),
                coders = [
                    EncodedStringCoder(allows_unicode=True),
                    CharacterArrayCoder()
                ],
                name = name
            )
        if (
            source.get("original_shape", stored.shape) != stored.shape
            or len(chunks) != stored.ndim
            or any(
                size > stored.sizes[dim] and dim not in unlimited
                for size, dim in zip(chunks, stored.dims, strict=True)
            )
        ):
            del source["chunksizes"]
    return source


@contextmanager
def staged(target: Path) -> Iterator[Path]:
    """
    Gives a writer a path in a private folder beside the target, replacing
    the target only once the writer has closed the file successfully. The
    writer creates the file, which so takes the permissions the umask gives
    a direct write.
    """
    target.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=target.parent) as folder:
        path = Path(folder) / target.name
        yield path
        path.replace(target)
