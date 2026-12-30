"""
Publishes completed files beside their temporary copies, and gives the
encoding each NetCDF-4 file is written with.
"""

from collections.abc import Hashable, Iterable, Iterator, Mapping
from contextlib      import contextmanager
from netCDF4         import default_fillvals
from numpy           import array_equal, asarray, dtype, errstate, isnan
from pathlib         import Path
from tempfile        import TemporaryDirectory
from xarray          import DataTree, Dataset, Variable, load_dataset
from xarray.backends.common     import ensure_dtype_not_object
from xarray.coding.strings      import CharacterArrayCoder, EncodedStringCoder
from xarray.conventions         import CF_RELATED_DATA, decode_cf_variable, encode_cf_variable
from xarray.core.duck_array_ops import array_equiv

DEFAULT_COMPRESSION = frozendict(complevel=4, shuffle=True, zlib=True)
"""
The compression settings for data variables in NetCDF-4 files.
"""

FILTERS = frozenset({"blosc", "bzip2", "compression", "szip", "zlib", "zstd"})
"""
The netCDF4 encoding keys that select a compression filter.
"""

FILTER_OPTIONS = frozenset({"blosc_shuffle", "szip_coding", "szip_pixels_per_block"})
"""
Options specific to Blosc and SZIP.
"""

DIGITS = frozenset({"least_significant_digit", "significant_digits"})
"""
Digit limits that netCDF4 applies after xarray encodes a variable.
"""

NETCDF_ENCODING = FILTERS | FILTER_OPTIONS | {
    *CF_RELATED_DATA,
    *DIGITS,
    "_Encoding",
    "_FillValue",
    "_Unsigned",
    "add_offset",
    "calendar",
    "char_dim_name",
    "chunksizes",
    "complevel",
    "contiguous",
    "dtype",
    "endian",
    "fletcher32",
    "missing_value",
    "quantize_mode",
    "scale_factor",
    "shuffle",
    "units"
}
"""
Source settings consumed by xarray's coders or the netCDF4 writer.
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
    entries after decoding, when integer promotion can make distinct stored
    values equal.
    """
    try:
        values = asarray(list(markers.values())).astype(
            encoding.get("dtype", variable.dtype),
            casting = "same_value"
        )
        if isnan(values).all():
            return True
        decoded = decoded_storage(encoding | markers, name, variable)
    except (ArithmeticError, ValueError):
        return False
    return variable.isnull().equals(decoded.isnull())


def compressed(
    encoding : Mapping[str, object],
    override : Mapping[str, object] = frozendict(),
    *,
    default  : bool = True
) -> dict[str, object]:
    """
    Lays the caller's `override` over a variable's own `encoding`, keeping
    the variable's packing and any compression filter it turns on. Where
    neither sets a filter, `default` gives the variable zlib at level 4
    with a byte shuffle. A bare `zlib=False` or `compression=None` disables
    compression, while the same flag beside a file's layout describes how it
    was stored.

    An override naming any filter, even to turn it off, replaces the filter
    the variable carries. A contiguous override drops the chunking and the
    filters, which netCDF4 applies only to chunked variables, and any other
    override drops the contiguous layout an uncompressed file records.

    Returns:
        The encoding `to_netcdf` reads for the variable.
    """
    dropped = {"contiguous"}
    if not any(encoding.get(key) for key in FILTERS):
        dropped |= FILTERS | FILTER_OPTIONS | {"complevel", "shuffle"}
        if (
            "source"             not in encoding
            and "original_shape" not in encoding
            and not ("contiguous" in encoding and encoding.get("complevel") == 0)
        ):
            if encoding.get("zlib") is False:
                dropped.remove("zlib")
            if "compression" in encoding and encoding["compression"] is None:
                dropped.remove("compression")
    kept = {key: value for key, value in encoding.items() if key not in dropped}
    if FILTERS.isdisjoint(override):
        if isinstance(szip := kept.get("szip"), Mapping):
            del kept["szip"]
            kept["compression"]           = "szip"
            kept["szip_coding"]           = szip["coding"]
            kept["szip_pixels_per_block"] = szip["pixels_per_block"]
            if kept.get("complevel") == 0:
                del kept["complevel"]
        elif isinstance(blosc := kept.get("blosc"), Mapping):
            del kept["blosc"]
            kept["compression"]   = blosc["compressor"]
            kept["blosc_shuffle"] = blosc["shuffle"]
        elif default and FILTERS.isdisjoint(kept):
            kept.update(DEFAULT_COMPRESSION)
    return merged_encoding(kept, override)


@errstate(invalid="raise", over="raise")
def decoded_storage(
    encoding : dict[str, object],
    name     : Hashable,
    variable : Variable
) -> Variable:
    """
    Applies xarray's packing, masking, and scaling, leaving the source
    encoding intact. A digit limit needs an in-memory file because netCDF4
    quantizes values after xarray packs them.
    """
    candidate          = variable.copy(deep=False)
    candidate.encoding = encoding
    if not DIGITS.isdisjoint(encoding):
        buffer = Dataset({name: candidate}).to_netcdf(engine="netcdf4")
        return load_dataset(buffer, engine="netcdf4").variables[name]
    return decode_cf_variable(name, encode_cf_variable(candidate, name=name))


def dimension_names(names: Iterable[Hashable] | None) -> tuple[Hashable, ...]:
    """
    Materializes the dimensions once for chunk validation and writing. A
    string names one dimension.
    """
    if names is None:
        return ()
    return (names,) if isinstance(names, str) else tuple(names)


def inherited_markers(
    encoding : dict[str, object],
    markers  : dict[str, object],
    name     : Hashable,
    variable : Variable
) -> dict[str, object]:
    """
    Keeps markers that distinguish missing entries after packing. For
    complete floating point data packed as integers, xarray still expects
    a marker, so check the NetCDF default before replacing a collision.
    Times stored as int64 need no marker unless a scale or offset alters the
    integer that stands for a missing time.

    Raises:
        ValueError: Integer storage needs an explicit missing value.
    """
    target = dtype(encoding.get("dtype", variable.dtype))
    if target.kind not in "iuf" or (
        markers and compatible_markers(
            encoding = encoding,
            markers  = markers,
            name     = name,
            variable = variable
        )
    ):
        return markers
    if target.kind in "iu":
        if (
            target == "int64"
            and variable.dtype.kind in "Mm"
            and {"add_offset", "scale_factor"}.isdisjoint(encoding)
        ):
            return {}
        if variable.isnull().any():
            raise ValueError(
                f"The missing entries of {name!r} have no marker as {target}. "
                "Set an explicit _FillValue or missing_value."
            )
        if variable.dtype.kind in "fMm":
            fallback = {"_FillValue": default_fillvals[target.str[1:]]}
            if not compatible_markers(
                encoding = encoding,
                markers  = fallback,
                name     = name,
                variable = variable
            ):
                raise ValueError(f"Set a nonconflicting _FillValue for {name!r}.")
            return fallback
    return {}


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


def preserves_values(
    encoding : dict[str, object],
    name     : Hashable,
    variable : Variable
) -> bool:
    """
    Compares decoded numbers in the original type, so integer promotion
    cannot hide a lost bit and the sign of zero survives. A missing entry
    matches whatever bits its NaN holds. Dates and durations may decode in
    different units.
    """
    scaled = not {"add_offset", "scale_factor"}.isdisjoint(encoding)
    target = dtype(encoding.get("dtype", variable.dtype))
    if variable.dtype.kind not in "iufMm" or target.kind not in "iufMm":
        return True
    if (
        target == variable.dtype
        and not scaled
        and DIGITS.isdisjoint(encoding)
        and {"_FillValue", "_Unsigned", "missing_value"}.isdisjoint(encoding)
    ):
        return True
    try:
        if variable.dtype.kind in "Mm":
            return variable.equals(decoded_storage(encoding, name, variable))
        if scaled and variable.dtype.kind in "iu":
            variable.values.astype(float, casting="same_value")
        values = decoded_storage(encoding, name, variable).values.astype(
            variable.dtype,
            casting = "same_value",
            copy    = False
        )
    except (ArithmeticError, ValueError):
        return False
    present = ~isnan(variable.values)
    return (
        array_equal(present, ~isnan(values))
        and values[present].tobytes() == variable.values[present].tobytes()
    )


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
    type, scale, or offset can turn a valid number into a missing value
    if it rounds to the source marker. Where two source markers identify
    missing entries, write both sets of entries with the file's fill value.
    Without a marker, xarray omits `_Unsigned`, so store those integers in
    their decoded type. Digit limits apply only on explicit request.

    Raises:
        ValueError: Integer storage would lose a missing entry or a change
                    in packing would alter a value.
    """
    source = {
        key: value for key, value in variable.encoding.items()
        if key not in DIGITS and key != "quantize_mode"
    }
    if "compression_opts" in source:
        match source.get("compression"), source.pop("compression_opts"):
            case "gzip", int(level): source.update(complevel=level, compression="zlib")
            case "szip", (coding, pixels):
                source["szip"] = {"coding": coding, "pixels_per_block": pixels}
            case "lzf" | int(), _: del source["compression"]
    if (
        source.get("_FillValue")        is not None
        and source.get("missing_value") is not None
        and not array_equiv(source["_FillValue"], source["missing_value"])
    ):
        del source["missing_value"]
    elif (missing := asarray(source.get("missing_value"))).size > 1:
        source["missing_value"] = missing.flat[0]
    if {"_FillValue", "missing_value"}.isdisjoint(override):
        markers = {
            key: source.pop(key) for key in ("_FillValue", "missing_value")
            if source.get(key) is not None
        }
        if markers or "dtype" in source or "dtype" in override:
            source.update(
                inherited_markers(
                    encoding = source | override,
                    markers  = markers,
                    name     = name,
                    variable = variable
                )
            )

    layout = merged_encoding(source, override)
    if (
        "_Unsigned" in source
        and {"_Unsigned", "dtype"}.isdisjoint(override)
        and variable.dtype.kind         in "iu"
        and layout.get("_FillValue")    is None
        and layout.get("missing_value") is None
    ):
        del source["_Unsigned"]
        source["dtype"] = variable.dtype
        layout          = merged_encoding(source, override)
    if not preserves_values(
        encoding = layout,
        name     = name,
        variable = variable
    ):
        target = dtype(layout.get("dtype", variable.dtype))
        raise ValueError(f"Repacking {name!r} as {target} would change its values.")

    if (chunks := source.get("chunksizes")) is not None:
        stored = variable
        if variable.dtype.kind in "OSTU":
            candidate          = variable.copy(deep=False)
            candidate.encoding = layout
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
