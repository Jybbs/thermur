"""
Publishes completed files beside their temporary copies, and gives the
encoding each NetCDF-4 file is written with.
"""

from collections.abc import Iterator, Mapping
from contextlib      import contextmanager
from pathlib         import Path
from tempfile        import TemporaryDirectory

FILTERS = frozenset({"blosc", "bzip2", "compression", "szip", "zlib", "zstd"})
"""
The netCDF4 encoding keys that select a compression filter.
"""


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
    a byte shuffle.

    An override naming any filter, even to turn it off, replaces the filter
    the variable carries. A contiguous override drops the chunking and the
    filters, which netCDF4 applies only to chunked variables, and any other
    override drops the contiguous layout an uncompressed file records.

    Returns:
        The encoding `to_netcdf` reads for the variable.
    """
    active     = any(encoding.get(key) for key in FILTERS)
    chosen     = not FILTERS.isdisjoint(override)
    contiguous = override.get("contiguous")
    dropped    = {"contiguous"}
    if contiguous or chosen or not active:
        dropped |= FILTERS
    if contiguous or not active:
        dropped |= {"complevel", "shuffle"}
    if contiguous:
        dropped |= {"chunksizes", "fletcher32"}

    kept = {key: value for key, value in encoding.items() if key not in dropped}
    if default and not (active or chosen or contiguous):
        kept |= {"complevel": 4, "shuffle": True, "zlib": True}
    return {**kept, **override}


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
