"""
Publishes completed files beside their temporary copies.
"""

from collections.abc import Iterator
from contextlib      import contextmanager
from pathlib         import Path
from tempfile        import NamedTemporaryFile


@contextmanager
def staged(target: Path) -> Iterator[Path]:
    """
    Gives a writer a private path on the target's filesystem, replacing the
    target only once the writer has closed the file successfully.
    """
    target.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(delete_on_close=False, dir=target.parent) as file:
        file.close()
        path = Path(file.name)
        yield path
        path.replace(target)
