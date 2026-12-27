"""
Holds the commands of the `thermur fetch` group, each a plain function the
app registers by its import path, of which the `data:fetch` task reaches
`thermur fetch sample`, and `thermur fetch held-out` fetches the windows no
setting is chosen on beside the sample.
"""

from thermur.environment.schemas import Fires, Sample
from thermur.repo.checkout       import Checkout


def held_out():
    """
    Fetches the held-out windows into the clone's `data/` folder.

    Downloads each window from the bucket keying it by its pinned SHA-256
    digest, checks it against that digest, and moves it into place beside
    the sample, then prints its path relative to the clone, which the
    `held_out_statistics` step reads it at. Exits nonzero at the first
    window whose download fails or whose digest differs from the pinned one,
    moving neither that window nor any after it.
    """
    root = Checkout.installed().root
    for window in Fires().windows.values():
        print(window.fetch(root).relative_to(root))


def sample():
    """
    Fetches the WRF-SFIRE sample into the clone's `data/` folder.

    Downloads the file from the bucket keying it by its pinned SHA-256
    digest, checks it against that digest, and moves it into place, then
    prints the path of the output the graph reads, relative to the clone,
    which the `simulation` setting takes. Exits nonzero, moving nothing,
    where the download fails or the file's digest differs from the pinned
    one.
    """
    root = Checkout.installed().root
    print(Sample().fetch(root).relative_to(root))
