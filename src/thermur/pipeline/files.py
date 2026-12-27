"""
Publishes completed files beside their temporary copies, and gives the
encoding each NetCDF-4 file is written with.
"""

from collections.abc import Iterator, Mapping
from contextlib      import contextmanager
from pathlib         import Path
from tempfile        import TemporaryDirectory


def compressed(encoding: Mapping[str, object]) -> dict[str, object]:
    """
    Gives a variable's `encoding` zlib at level 4 behind a byte shuffle,
    both lossless, where it turns on no compression filter of its own,
    keeping every other key it holds, such as its `dtype`, `_FillValue`,
    and `scale_factor`.

    A filter the encoding already turns on stays as set, whereas the
    `contiguous` layout a file read without compression records goes, since
    netCDF4 compresses only chunked variables.

    Returns:
        The encoding `to_netcdf` reads for the variable.
    """
    if any(
        encoding.get(key)
        for key in ("blosc", "bzip2", "compression", "szip", "zlib", "zstd")
    ):
        return dict(encoding)
    return {key: value for key, value in encoding.items() if key != "contiguous"} | {
        "complevel" : 4,
        "shuffle"   : True,
        "zlib"      : True
    }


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
