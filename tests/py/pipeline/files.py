"""
Pins how `staged` publishes a completed file.
"""

from os      import umask
from pathlib import Path

from thermur.pipeline.files import staged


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
