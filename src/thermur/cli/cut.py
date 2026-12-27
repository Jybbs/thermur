"""
Holds the commands of the `thermur cut` group, each a plain function the
app registers by its import path, of which `thermur cut sample` writes the
sample `thermur fetch sample` downloads and `thermur cut held-out` writes
one of the windows `thermur fetch held-out` downloads.
"""

from thermur.environment.schemas import Fires, Sample
from thermur.environment.wrf     import WrfOutput
from thermur.pipeline.settings   import Settings
from thermur.repo.checkout       import Checkout


def held_out(source: str):
    """
    Cuts one held-out window into the clone's `data/` folder.

    Crops the output at `source` to the snapshots and the rectangle pinned
    for the held-out window cut from it, as `thermur cut sample` crops the
    sample, checks that the window holds a developed plume at the figures
    pinned for it and that what it read has the SHA-256 digest pinned for
    it, and writes it as one NetCDF-4 file compressed with zlib, then prints
    the path of the file relative to the clone. Exits nonzero, writing
    nothing, where `source` names an output no held-out window is cut from,
    naming each one that is, where the window misses a figure it is held to,
    or where the digest differs.

    Args:
        source: The full output a held-out window is cut from, such as
                `wrfout_W3F7R4`, as a path or as the HTTPS address the
                dataset serves it at.
    """
    root, window = Checkout.installed().root, Fires().cut_from(source)
    output       = WrfOutput.from_sample(source, sample=window, settings=Settings())
    print(output.write(root / window.path, sample=window).relative_to(root))


def sample(source: str):
    """
    Cuts the WRF-SFIRE sample into the clone's `data/` folder.

    Crops the output at `source` to the snapshots and the rectangle the
    sample pins under the crop the graph reads, reading only the bytes the
    crop covers where `source` is an address, checks that the window holds
    a developed plume at the figures the sample pins and that what it read
    has the SHA-256 digest the sample pins, and writes it as one NetCDF-4
    file compressed with zlib, then prints the path of the file relative to
    the clone. Exits nonzero, writing nothing, where `source` names another
    output than the one the sample is cut from, where the window misses a
    figure it is held to, naming each one it misses, or where the digest
    differs.

    Args:
        source: The full output the sample is cut from, such as
                `wrfout_W5F7R4`, as a path or as the HTTPS address the
                dataset serves it at.
    """
    root, pinned = Checkout.installed().root, Sample()
    output       = WrfOutput.from_sample(source, sample=pinned, settings=Settings())
    print(output.write(root / pinned.path, sample=pinned).relative_to(root))
