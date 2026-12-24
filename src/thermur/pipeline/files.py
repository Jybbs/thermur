"""
Publishes completed files beside their temporary copies.
"""

from collections.abc import Iterator
from contextlib      import contextmanager
from pathlib         import Path
from tempfile        import TemporaryDirectory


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
