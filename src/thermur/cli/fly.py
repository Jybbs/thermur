"""
Holds `fly`, the command `thermur fly` runs, flying the reference flight or
computing the steps of the graph it names.
"""

from cyclopts import Parameter
from sys      import maxsize
from typing   import Annotated
from xarray   import set_options

from thermur.pipeline.graph    import Graph
from thermur.pipeline.settings import Settings


def fly(
    *steps   : str,
    settings : Annotated[Settings | None, Parameter(name="*")] = None
):
    """
    Flies the flock through the graph, recording the run under `data/runs/`.

    With no step named, flies the reference flight through the parametric
    threat, or through the output `--simulation` names, then saves the
    flight's frames and statistics and prints the statistics. With step
    names, computes those steps and whatever they read, saving each table
    among them and printing each, every variable of a table listed. Exits
    nonzero, computing nothing, where a name matches no step, and with
    status 2 where a flag fails its bound.

    Args:
        steps: Each step of the graph to compute.
    """
    results = Graph(recorded=True, settings=settings or Settings()).compute(
        *steps or ("frames", "statistics")
    )
    with set_options(display_max_rows=maxsize):
        for name in steps or ("statistics",):
            print(results[name])
