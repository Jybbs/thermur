"""
Publishes completed files beside their temporary copies, and gives the
encoding each NetCDF-4 file is written with.
"""

from collections.abc import Hashable, Iterable, Iterator, Mapping
from contextlib      import contextmanager
from pathlib         import Path
from tempfile        import TemporaryDirectory


def compressed(
    names     : Iterable[Hashable],
    overrides : Mapping[Hashable, Mapping[str, object]]
) -> dict[Hashable, dict[str, object]]:
    """
    Gives each variable in `names` zlib at level 4 behind a byte shuffle,
    both lossless, laying any entry `overrides` holds for a variable over
    them, and keeping an override on a variable outside `names` as given.

    Returns:
        The encoding `to_netcdf` reads, keyed by variable name.
    """
    return {name: dict(entry) for name, entry in overrides.items()} | {
        name: {
            "complevel" : 4,
            "shuffle"   : True,
            "zlib"      : True,
            **overrides.get(name, {})
        }
        for name in names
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
