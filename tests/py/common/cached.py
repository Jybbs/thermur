"""
Declares the stand-in Hamilton steps the cache cases run, meaning arrays of
different precisions, two components holding the same parameter, a list and
a tuple holding the same items, and a table and a tree the cache stores as
NetCDF files.
"""

from hamilton.function_modifiers import cache
from numpy  import arange, ndarray
from xarray import DataTree, Dataset

from thermur.controller.components import Constant
from thermur.environment.schemas   import Record


class Pitch(Record):
    """
    A stand-in component declaring the one parameter `Constant` declares,
    under the same default.
    """

    coupling_per_s: float = 0.6
    """
    The rate at which a drone levels toward its neighbors, in reciprocal
    seconds.
    """


@cache(format="netcdf")
def netcdf_table() -> Dataset:
    """
    Builds a table of three values, which the cache stores as a NetCDF file.
    """
    return Dataset({"t": ("x", arange(3.0))}, attrs={"units": "K"})


def constant() -> Constant:
    """
    Builds the constant coupling at its default.
    """
    return Constant()


def doubles(singles: ndarray) -> ndarray:
    """
    Converts the three values to double precision.
    """
    return singles.astype("float64")


def pair_list() -> list[int]:
    """
    Builds a list of two numbers.
    """
    return [1, 2]


@cache(format="netcdf")
def netcdf_tree() -> DataTree:
    """
    Builds a tree holding a table of three values under one child, which the
    cache stores as a NetCDF file.
    """
    return DataTree.from_dict(
        {"/": Dataset(), "/n3": Dataset({"t": ("x", arange(3.0))})}
    )


def pair_tuple() -> tuple[int, int]:
    """
    Builds a tuple holding the numbers `pair_list` holds.
    """
    return (1, 2)


def pitch() -> Pitch:
    """
    Builds the stand-in pitch component at its default.
    """
    return Pitch()


def singles() -> ndarray:
    """
    Builds a single-precision array of three values.
    """
    return arange(3, dtype="float32")
