"""
Holds the records the fire data is read through, meaning `Conditions`,
`Crop`, `Deposit`, `Fires`, `Grid`, `License`, `ParametricThreat`, `Pick`,
`Ranges`, and `Sample`, beside the constants WRF and the wrf-python
diagnostics share, the bounds a record's field takes, `documented`, which
gives each field of an `equinox.Module` its docstring, and `output_name`,
which reads the name of the output a path or an address names.
"""

from ast                import AnnAssign, Constant, Expr, parse
from dataclasses        import fields
from equinox            import Module
from hashlib            import file_digest
from importlib.metadata import version
from inspect            import cleandoc, getsource
from itertools          import combinations, pairwise
from math               import isnan
from numpy              import arange, atleast_1d, tanh, zeros
from pathlib            import Path, PurePosixPath
from pydantic           import BaseModel, Field, model_validator
from re                 import IGNORECASE, escape, fullmatch, search
from shutil             import copyfileobj
from textwrap           import dedent
from typing             import Annotated, BinaryIO, ClassVar, Self
from urllib.parse       import urlsplit
from urllib.request     import Request, urlopen
from xarray             import DataArray, Dataset, open_dataset

from thermur.pipeline.files import staged

# `BASE_K`, `DRY_AIR_J_KG_K`, `GRAVITY_M_S2`, `HEAT_CAPACITY_J_KG_K`, and
# `REFERENCE_PA` hold the constants wrf-python's `wrf_constants` names `T_BASE`,
# `RD`, `G`, `CP`, and `P1000MB`, meaning in that order the potential
# temperature the perturbation `T` departs from, the gas constant of dry air,
# the gravitational acceleration, the specific heat of dry air at constant
# pressure, and the pressure potential temperature is referred to.
type Count           = Annotated[int, Field(ge=1)]
type Fuel            = Annotated[int, Field(ge=1, le=13)]
type NonNegative     = Annotated[float, Field(ge=0)]
type Positive        = Annotated[float, Field(gt=0)]
type Range           = tuple[float, float]
type Span            = Range | None
BASE_K               = 300.0
DRY_AIR_J_KG_K       = 287.0
GRAVITY_M_S2         = 9.81
HEAT_CAPACITY_J_KG_K = 1004.5
REFERENCE_PA         = 100000.0


class Conditions(BaseModel, extra="forbid", frozen=True, use_attribute_docstrings=True):
    """
    The conditions one simulation of the plume dataset was run under, as
    the dataset's README reads them from the name of its output, which is
    `wrfout_W*F*R*` followed by an `L*` where the fireline departs from the
    standard length, a `T` for a domain 5,000 m deep, and an `E` for a run
    of 30 minutes.
    """

    fuel: Fuel
    """
    The Anderson fuel category set at the ground, from 1 to 13.
    """

    sounding: str
    """
    The label of the sounding the atmosphere starts from, such as `R4`.
    """

    wind_m_s: Positive
    """
    The uniform wind the simulation's spin-up starts from, in meters per
    second.
    """

    fireline_km: Positive = 2.0
    """
    The length of the line the fire is lit along, in kilometers, by default
    the standard length a name carrying no `L` stands for.
    """

    @classmethod
    def from_name(cls, simulation: str) -> Self:
        """
        Reads the conditions out of `simulation`, the name of an output.

        Raises:
            ValueError: Where `simulation` does not follow the dataset's
                        naming.
        """
        named = fullmatch(
            r"wrfout_W(?P<wind_m_s>\d+)F(?P<fuel>\d+)(?P<sounding>R\d)"
            r"(?:L(?P<fireline_km>\d))?T?E?",
            simulation
        )
        if not named:
            raise ValueError(
                f"`{simulation}` does not name an output of the plume dataset, "
                "`wrfout_W*F*R*` with an optional `L*`, `T`, and `E`"
            )

        return cls(
            **{name: value for name, value in named.groupdict().items() if value}
        )


class Crop(BaseModel, extra="forbid", frozen=True, use_attribute_docstrings=True):
    """
    The window, the neighborhood, and the band a WRF-SFIRE output is
    cropped to before any other field loads, reading only its times and its
    base-state geopotential, and the fixed heights its fields are regridded
    onto.
    """

    floor_m: Positive = 20.0
    """
    The lowest fixed height above the ground, in meters.
    """

    levels: Count = 25
    """
    The number of fixed heights, which reach 500 m above the ground at the
    default floor and spacing.
    """

    spacing_m: Positive = 20.0
    """
    The distance between neighboring fixed heights, in meters.
    """

    window_s: Span = None
    """
    The first and the last time kept, in seconds since the simulation
    started, or `None` to keep every snapshot.
    """

    x_m: Span = None
    """
    The westernmost and the easternmost mass point kept, in meters from the
    domain's western edge, or `None` to keep every column.
    """

    y_m: Span = None
    """
    The southernmost and the northernmost mass point kept, in meters from
    the domain's southern edge, or `None` to keep every row.
    """

    @property
    def heights(self) -> DataArray:
        """
        Lays out the fixed heights above the ground, evenly spaced
        from `floor_m`, along a `height` dimension carrying them as its
        coordinate.
        """
        heights = self.floor_m + self.spacing_m * arange(self.levels)
        return DataArray(heights, coords={"height": heights}, dims="height")


class Deposit(BaseModel, extra="forbid", frozen=True, use_attribute_docstrings=True):
    """
    The WRF-SFIRE LES Synthetic Wildfire Plume Dataset as its DataCite
    record gives it, which CC BY 4.0 requires a copy to credit.
    """

    creators: tuple[str, ...] = ("Nadya Moisseeva", "Roland Stull")
    """
    The dataset's creators, in the order its record lists them.
    """

    doi: str = "10.20383/102.0314"
    """
    The DOI the dataset is registered under.
    """

    publisher: str = (
        "Federated Research Data Repository / dépôt fédéré de données de recherche"
    )
    """
    The repository publishing the dataset.
    """

    title: str = "WRF-SFIRE LES Synthetic Wildfire Plume Dataset"
    """
    The dataset's title.
    """

    year: Count = 2020
    """
    The year the dataset was published.
    """

    @property
    def address(self) -> str:
        """
        Composes the address `doi` resolves at.
        """
        return f"https://doi.org/{self.doi}"

    @property
    def authors(self) -> str:
        """
        Joins the names of `creators` in one phrase.
        """
        return " and ".join(self.creators)

    @property
    def credit(self) -> str:
        """
        Credits the dataset on one line by its title, its creators, and the
        address of its DOI.
        """
        return f"{self.title} by {self.authors}, {self.address}"

    @property
    def surnames(self) -> tuple[str, ...]:
        """
        Reads the last word of each creator's name.
        """
        return tuple(creator.rpartition(" ")[2] for creator in self.creators)


class Grid(BaseModel, extra="forbid", frozen=True, use_attribute_docstrings=True):
    """
    The grid a `ParametricThreat` lays its dataset out on, spaced as the
    WRF-SFIRE plume dataset spaces its simulations horizontally and in time.
    """

    columns: Count = 100
    """
    The number of mass points from west to east.
    """

    interval_s: Positive = 15.0
    """
    The time between neighboring snapshots, in seconds, the interval each
    output of the plume dataset is written at.
    """

    level_m: Positive = 20.0
    """
    The depth of each model level, in meters.
    """

    levels: Count = 30
    """
    The number of model levels.
    """

    rows: Count = 50
    """
    The number of mass points from south to north.
    """

    snapshots: Count = 9
    """
    The number of snapshots, which span two minutes at the default interval.
    """

    spacing_m: Positive = 40.0
    """
    The distance between neighboring mass points, in meters, the horizontal
    spacing of the plume dataset.
    """

    @property
    def centers(self) -> DataArray:
        """
        Places each mass point east of the domain's western edge, in meters,
        along `west_east`.
        """
        return DataArray(
            (arange(self.columns) + 0.5) * self.spacing_m,
            dims = "west_east"
        )

    @property
    def depths(self) -> DataArray:
        """
        Places each staggered level above the ground, in meters, along
        `bottom_top_stag`.
        """
        return DataArray(arange(self.levels + 1) * self.level_m, dims="bottom_top_stag")

    @property
    def extent_m(self) -> tuple[float, float, float]:
        """
        Measures the domain east from its western edge, north from its
        southern one, and up from the ground to its top level's face, in
        meters.
        """
        return (self.length_m, self.rows * self.spacing_m, self.levels * self.level_m)

    @property
    def heights(self) -> DataArray:
        """
        Places each model level's center above the ground, in meters, along
        `bottom_top`.
        """
        return DataArray((arange(self.levels) + 0.5) * self.level_m, dims="bottom_top")

    @property
    def length_m(self) -> float:
        """
        Measures the domain from its western edge to its eastern one, in
        meters.
        """
        return self.columns * self.spacing_m

    @property
    def seconds(self) -> DataArray:
        """
        Places each snapshot in seconds since the first, along `Time`.
        """
        return DataArray(arange(self.snapshots) * self.interval_s, dims="Time")

    @property
    def sizes(self) -> dict[str, int]:
        """
        Sizes each dimension WRF names, a staggered dimension holding one
        point more than the mass points it bounds.
        """
        mass = {
            "bottom_top"  : self.levels,
            "south_north" : self.rows,
            "west_east"   : self.columns
        }
        return {"Time": self.snapshots} | mass | {
            f"{name}_stag": size + 1 for name, size in mass.items()
        }

    @property
    def span_s(self) -> float:
        """
        Measures the time from the first snapshot to the last, in seconds.
        """
        return (self.snapshots - 1) * self.interval_s

    def zeros(self, *dimensions: str) -> DataArray:
        """
        Lays out zeros over the WRF dimensions `dimensions` names, in that
        order, each sized as `sizes` gives it.
        """
        return DataArray(
            zeros([self.sizes[name] for name in dimensions]),
            dims = dimensions
        )


class License(BaseModel, extra="forbid", frozen=True, use_attribute_docstrings=True):
    """
    The license the plume dataset is published under, which the sample stays
    under.
    """

    address: str = "https://creativecommons.org/licenses/by/4.0/"
    """
    The address of the license's terms.
    """

    name: str = "CC BY 4.0"
    """
    The license's name.
    """

    @property
    def credit(self) -> str:
        """
        Names the license on one line beside the address of its terms.
        """
        return f"{self.name}, {self.address}"


class Ranges(BaseModel, extra="forbid", frozen=True, use_attribute_docstrings=True):
    """
    The values each field `WrfOutput` converts may take, which a misread
    variable or a fill value falls outside.
    """

    height_m: Range = (0.0, 5000.0)
    """
    The height above the ground a mass point may take, in meters, from the
    ground to the top of the plume dataset's deepest simulations.
    """

    temperature_k: Range = (183.95, 1603.15)
    """
    The air temperature a mass point may take, in kelvin, from the -89.2 °C
    recorded at Vostok station, the lowest at the Earth's surface, to the
    1,330 °C peak air temperatures exceeded inside a boreal crown fire.
    """

    wind_m_s: Range = (-113.3, 113.3)
    """
    The wind along each axis a mass point may take, in meters per second,
    either way up to the 113.3 m/s gust recorded on Barrow Island, the
    world record.
    """


class ParametricThreat(
    BaseModel,
    extra                    = "forbid",
    frozen                   = True,
    use_attribute_docstrings = True
):
    """
    A front of hot air entering the domain at its western edge as the first
    snapshot is written and advancing east at a steady speed, the cells it
    has passed burning, laid out as the dataset a WRF-SFIRE output holds so
    every conversion of `WrfOutput` reads it as it reads a simulation.

    The air holds the potential temperature WRF's base state takes at every
    height, warmed behind the front by `anomaly_k`, which a hyperbolic
    tangent of scale `edge_m` carries to zero ahead of it, and the smoke
    tracer follows the same profile from one behind the front to zero ahead.
    """

    anomaly_k: Positive = 20.0
    """
    The potential temperature behind the front in excess of the air ahead
    of it, in kelvin.
    """

    edge_m: Positive = 40.0
    """
    The scale of the hyperbolic tangent carrying the anomaly to zero ahead of
    the front, in meters, one grid spacing by default, so 76% of the anomaly
    falls within this distance on either side of the front.
    """

    grid: Grid = Grid()
    """
    The grid the dataset is laid out on.
    """

    speed_m_s: NonNegative = 1.0
    """
    The speed at which the front advances east, in meters per second.
    """

    @property
    def dataset(self) -> Dataset:
        """
        Lays the front out under the variable and dimension names WRF
        writes, in single precision as WRF writes them.

        The base state is the hydrostatic atmosphere whose potential
        temperature holds `BASE_K` at every height and whose pressure holds
        `REFERENCE_PA` at the ground, so the air ahead of the front cools
        with height at the dry adiabatic lapse rate. The winds are still,
        and the ground heat flux `GRNHFX` holds one watt per square meter on
        each cell whose center the front has reached and zero elsewhere.
        """
        grid     = self.grid
        mass     = grid.zeros("Time", "bottom_top", "south_north", "west_east")
        faces    = grid.zeros("Time", "bottom_top_stag", "south_north", "west_east")
        front    = self.speed_m_s * grid.seconds
        profile  = (1 - tanh((grid.centers - front) / self.edge_m)) / 2
        exner    = 1 - GRAVITY_M_S2 * grid.heights / (HEAT_CAPACITY_J_KG_K * BASE_K)
        pressure = REFERENCE_PA * exner ** (HEAT_CAPACITY_J_KG_K / DRY_AIR_J_KG_K)
        return Dataset(
            {
                "GRNHFX" : mass.isel(bottom_top=0, drop=True) + (grid.centers <= front),
                "P"      : mass,
                "PB"     : mass + pressure,
                "PH"     : faces,
                "PHB"    : faces + GRAVITY_M_S2 * grid.depths,
                "T"      : mass + self.anomaly_k * profile,
                "U" : grid.zeros("Time", "bottom_top", "south_north", "west_east_stag"),
                "V" : grid.zeros("Time", "bottom_top", "south_north_stag", "west_east"),
                "W" : faces,
                "XTIME"  : grid.seconds / 60,
                "tr17_1" : mass + profile
            },
            attrs = {"DX": grid.spacing_m, "DY": grid.spacing_m}
        ).astype("float32")

    @model_validator(mode="after")
    def held(self) -> Self:
        """
        Holds the front and five times `edge_m` ahead of it at or west of
        the center of the first column a median over the columns reads,
        through the last snapshot, so the median `WrfOutput.ambient` takes
        still reads the air ahead of the front, the anomaly having fallen
        under 0.005% of itself that far ahead.

        Raises:
            ValueError: Where the front's edge passes that column's center
                        by the last snapshot.
        """
        middle = float(self.grid.centers[(self.grid.columns - 1) // 2])
        reach  = self.speed_m_s * self.grid.span_s + 5 * self.edge_m
        if reach > middle:
            raise ValueError(
                f"The front's edge reaches {reach:g} m by the last snapshot, past "
                f"the column at {middle:g} m a median reads on a domain "
                f"{self.grid.length_m:g} m long"
            )

        return self


class Sample(BaseModel, extra="forbid", frozen=True, use_attribute_docstrings=True):
    """
    The WRF-SFIRE sample the `thermur fetch sample` command downloads and
    the `thermur cut sample` command writes, one window of one simulation's
    output pinned to its SHA-256 digest, which keys the file in the bucket
    serving it, beside the figures the window measures.
    """

    burning_m2: tuple[NonNegative, NonNegative] = (1272000.0, 1443200.0)
    """
    The area of the cells whose ground heat flux shows burning, in the first
    snapshot and in the last, in square meters.
    """

    dataset: Deposit = Deposit()
    """
    The dataset the sample is cut from.
    """

    digest: Annotated[str, Field(
        pattern = r"^[0-9a-f]{64}$"
    )] = "6e9eed4b67be50f4fe4509b198f30df85261c2347e5ca3c27f117dd5d22c82df"
    """
    The SHA-256 digest of the file.
    """

    file: Path = Path("wrf_sample.nc")
    """
    The file the bucket serves the sample as, under the name the fetch
    writes it by.
    """

    folder: Path = Path("data/samples")
    """
    The folder the fetch writes the file into, relative to the clone.
    """

    format: str = "NetCDF-4"
    """
    The format the cut writes the file in.
    """

    host: str = "https://data.thermur.fyi"
    """
    The address of the public Cloudflare R2 bucket serving the file, on its
    custom domain.
    """

    hottest_k: Positive = 322.0
    """
    The hottest air on the fixed heights in any snapshot, in kelvin.
    """

    license: License = License()
    """
    The license the sample stays under.
    """

    simulation: str = "wrfout_W5F7R4"
    """
    The output of the plume dataset the sample is cut from.
    """

    timeout_s: Positive = 60.0
    """
    The longest the download waits on the connection or on one read, in
    seconds.
    """

    times_s: tuple[float, ...] = (
        4680.0, 4695.0, 4710.0, 4725.0, 4740.0,
        4755.0, 4770.0, 4785.0, 4800.0
    )
    """
    The time of each snapshot the output holds, in seconds since the simulation
    started.
    """

    window_digest: Annotated[str, Field(
        pattern = r"^[0-9a-f]{64}$"
    )] | None = "6603d83b830a2f7693543517c8b68490d23a9385581a753fa1213bfd8e3a25d8"
    """
    The SHA-256 digest of what a cut reads from `simulation`, over the values
    and the attributes of each variable, which every cut is checked against
    before it is written. A cut is refused where it is `None`.
    """

    x_m: Range = (0.0, 5000.0)
    """
    The westernmost and the easternmost mass point the sample keeps, in
    meters from the domain's western edge, its 125 columns holding the roost
    spanning 0 to 2000 m and the smoke above 1% of its peak, which reaches
    4340 m east.
    """

    y_m: Range = (0.0, 6500.0)
    """
    The southernmost and the northernmost mass point the sample keeps, in
    meters from the domain's southern edge, its 163 rows holding the roost
    spanning 0 to 2000 m and the smoke above 1% of its peak, which reaches
    6340 m north.
    """

    @property
    def address(self) -> str:
        """
        Composes the address the file downloads from, keyed under `host` by
        `digest`, so each cut of the sample takes an address of its own.
        """
        return f"{self.host}/samples/{self.digest}/{self.file.as_posix()}"

    @property
    def attributes(self) -> dict[str, str]:
        """
        Composes the global attributes a written sample carries, its
        `license` and its `source`, which names `simulation` and credits
        `dataset`.
        """
        return {
            "license" : self.license.credit,
            "source"  : f"Cut from {self.simulation} of the {self.dataset.credit}"
        }

    @property
    def conditions(self) -> Conditions:
        """
        Reads the conditions `simulation` was run under out of its name.
        """
        return Conditions.from_name(self.simulation)

    @property
    def interval_s(self) -> float:
        """
        Measures the gap between neighboring snapshots of `times_s`, in
        seconds.

        Raises:
            ValueError: Where the snapshots stand at no gap, or at more
                        than one.
        """
        (interval,) = {after - before for before, after in pairwise(self.times_s)}
        return interval

    @property
    def length_m(self) -> float:
        """
        Measures the length the sample covers from west to east across
        `x_m`, in meters.
        """
        return self.x_m[1] - self.x_m[0]

    @property
    def path(self) -> Path:
        """
        Places the file under `folder`, relative to the clone.
        """
        return self.folder / self.file

    @property
    def request(self) -> Request:
        """
        Prepares the request for the file at `address`, naming the client as
        the package at its installed version, such as `thermur/0.1.0`, and
        nothing about the reader running it.
        """
        return Request(
            self.address,
            headers = {"User-Agent": f"thermur/{version('thermur')}"}
        )

    @property
    def window_s(self) -> Range:
        """
        Bounds the window the sample holds by its first and its last
        snapshot, in seconds since the simulation started.
        """
        return self.times_s[0], self.times_s[-1]

    def check(self, plume: Dataset, *, duration_s: float):
        """
        Checks that `plume`, the figures `WrfOutput.plume` measures in each
        snapshot of a window, holds a developed plume at the figures the
        sample pins, meaning that:

        - Its snapshots fall at `times_s`, spanning at least `duration_s`
        - A cell burns in every snapshot
        - The hottest air above the burning cells in every snapshot exceeds
          the ambient profile by more than the ambient convection does in any
        - Its burning areas and its hottest air match `burning_m2` and
          `hottest_k`, the air to a tenth of a kelvin

        Raises:
            ValueError: Where any of those fails, naming each one that does.
        """
        times    = plume.Time.values.tolist()
        burning  = plume.burning_m2.values.tolist()
        hottest  = round(float(plume.hottest_k.max()), 1)
        warmest  = float(plume.convected_k.max())
        failures = [
            message
            for message, failed in {
                f"falls at {times} s rather than at {list(self.times_s)} s": times != list(
                    self.times_s
                ),

                "holds a snapshot in which no cell burns": 0 in burning,

                f"burns {burning[0]:,.0f} and {burning[-1]:,.0f} m² rather than the "
                f"pinned {self.burning_m2[0]:,.0f} and {self.burning_m2[-1]:,.0f} m²": (
                    burning[0],
                    burning[-1]
                ) != self.burning_m2,

                "holds no air the smoke has not reached, so no ambient convection "
                "is measured": isnan(warmest),

                "holds a snapshot whose air above the fire exceeds the ambient "
                f"profile by no more than the {warmest:.1f} K the ambient "
                "convection reaches": (plume.heated_k <= warmest).any(),

                f"reaches {hottest:g} K rather than the pinned {self.hottest_k:g} K":
                    hottest != self.hottest_k,

                f"spans {times[-1] - times[0]:g} s, short of {duration_s:g} s":
                    times[-1] - times[0] < duration_s
            }.items()
            if failed
        ]
        if failures:
            raise ValueError(f"The window {', and '.join(failures)}")

    def confirm(self, digest: str):
        """
        Holds `digest`, the one a cut computes over what it read, to
        `window_digest`.

        Raises:
            ValueError: Where no digest is pinned or the two differ, naming
                        `digest`.
        """
        if self.window_digest is None:
            raise ValueError(
                f"No digest pins what is read from `{self.simulation}`. To pin it, cut "
                "from a whole copy matching its publisher's checksum and record "
                f"{digest} as `Sample.window_digest`"
            )
        if digest != self.window_digest:
            raise ValueError(
                f"The window read from `{self.simulation}` hashes to `{digest}` rather "
                f"than the pinned `{self.window_digest}`. Either the output was "
                "replaced or changed, or `[tool.thermur.crop]` keeps other heights "
                "than those the digest was taken under"
            )

    def fetch(self, root: Path) -> Path:
        """
        Downloads the file into a temporary one under `folder`, waiting
        on the connection and on each read for at most `timeout_s`, checks
        it against `digest` through `hashlib.file_digest`, and moves it to
        `path`, replacing any copy already there.

        Args:
            root: The clone `folder` sits under.

        Returns:
            The path of the file once moved.

        Raises:
            ValueError: Where the file's digest differs from `digest`,
                        before anything is moved, leaving no download
                        behind.
        """
        target = root / self.path
        with staged(target) as path, path.open("w+b") as file:
            with urlopen(self.request, timeout=self.timeout_s) as response:
                copyfileobj(response, file)

            file.seek(0)
            self.verify(file)

        return target

    def named_in(self, text: str) -> bool:
        """
        Finds `simulation` in `text` as a whole name in any case, so
        that `wrfout_W3F7R4` stands in `Cut from WRFOUT_W3F7R4.` and in
        `wrfout_W3F7R4.nc` but not in `wrfout_W3F7R4L1`.
        """
        return search(
            rf"(?<![^\W_]){escape(self.simulation)}(?![^\W_])",
            text,
            IGNORECASE
        ) is not None

    def verify(self, file: BinaryIO):
        """
        Holds what `file` reads from its current position to `digest`
        through `hashlib.file_digest`.

        Raises:
            ValueError: Where the two differ, naming the digest `file`
                        takes.
        """
        if (digest := file_digest(file, "sha256").hexdigest()) != self.digest:
            raise ValueError(
                f"`{self.file}` hashes to `{digest}` rather than the pinned "
                f"`{self.digest}`"
            )


class Pick(BaseModel, extra="forbid", frozen=True, use_attribute_docstrings=True):
    """
    One window of the plume dataset held out of every choice of a setting,
    pinned, checked, cut, and fetched as the sample is, beside the reason
    its simulation was picked.
    """

    reason: str
    """
    The reason the simulation was picked, as one sentence with no closing
    period.
    """

    window: Sample
    """
    The window, each figure and digest pinned as the sample pins its own.
    """


class Fires(BaseModel, extra="forbid", frozen=True, use_attribute_docstrings=True):
    """
    The fires a flight reads, declared once as those the settings are chosen
    on and those held out.

    The settings are chosen on the parametric threat, which a flight reads
    wherever `simulation` names no output, and on `sample`. No setting is
    chosen on a window of `held_out`, each cut from a simulation that took
    no part in any choice, and the held-out statistics alone read them.
    """

    winds_m_s: ClassVar[Range] = (3.0, 12.0)
    """
    The lowest and the highest wind a simulation of the plume dataset starts
    from, in meters per second, as the dataset's README gives them.
    """

    held_out: tuple[Pick, ...] = (
        Pick(
            reason = "The lowest wind in the dataset, 3 m/s, under the sample's "
            "sounding, fuel, and fireline length",
            window = Sample(
                burning_m2 = (1224000.0, 1320000.0),
                digest     = "4d7ccaca08b2b81fa658738470eec88a"
                "d4af371c8d55ea8923b1df167731f55e",
                file          = Path("wrf_W3F7R4.nc"),
                hottest_k     = 326.0,
                simulation    = "wrfout_W3F7R4",
                window_digest = "8bfa14877e97d3acff7d0159b67c6d00"
                "50cdcc43389b483a0f7b0f87d660f898",
                y_m = (2500.0, 7500.0)
            )
        ),
        Pick(
            reason = "The highest wind in the dataset, 12 m/s, under the sample's "
            "sounding, fuel, and fireline length",
            window = Sample(
                burning_m2 = (1508800.0, 1675200.0),
                digest     = "0decc794c71819011a941f361242e5b1"
                "5b7b6405d8382653646315bb072ef108",
                file          = Path("wrf_W12F7R4.nc"),
                hottest_k     = 321.5,
                simulation    = "wrfout_W12F7R4",
                window_digest = "6c7fbd2ada144eaa26c82fc05cdbccfa"
                "3e05d5a5991b00b5e033bea1f196211c",
                y_m = (2500.0, 7500.0)
            )
        ),
        Pick(
            reason = "Another sounding, `R0`, under the sample's wind, fuel, and "
            "fireline length, its air near the ground about 8 K warmer than the "
            "sample's",
            window = Sample(
                burning_m2 = (1342400.0, 1492800.0),
                digest     = "7c9fc9793bdf86f88d8a1ff6f14d63c5"
                "ae9bbc0e0f2cfc4e45ce0ceb4a5a5e6d",
                file          = Path("wrf_W5F7R0.nc"),
                hottest_k     = 331.9,
                simulation    = "wrfout_W5F7R0",
                window_digest = "42cec80ce723f9f670284002950e5522"
                "53cea635dac45987d017350caa2f18a3",
                y_m = (2500.0, 7500.0)
            )
        ),
        Pick(
            reason = "Another fuel, category 13, under the sample's wind, sounding, "
            "and fireline length, its hottest air about 60 K above the sample's",
            window = Sample(
                burning_m2 = (1257600.0, 1366400.0),
                digest     = "aa9405354a64abd35aeb6f2ead3b8f4f"
                "45e9dd82b54a156f32a26ad841ebde42",
                file          = Path("wrf_W5F13R4.nc"),
                hottest_k     = 382.7,
                simulation    = "wrfout_W5F13R4",
                window_digest = "7f386ecfab7c2bf0c665a01f6993d96d"
                "a64ce7825e0285e39cdc64ed3ebdb6da",
                y_m = (2500.0, 7500.0)
            )
        ),
        Pick(
            reason = "The shortest fireline in the dataset, 1 km, under the sample's "
            "sounding and fuel at a wind of 4 m/s",
            window = Sample(
                burning_m2 = (500800.0, 531200.0),
                digest     = "c2e052b38642eb81105afa81eb81806f"
                "b8cdbd86ece82ff6685cb8ee0505c939",
                file          = Path("wrf_W4F7R4L1.nc"),
                hottest_k     = 316.4,
                simulation    = "wrfout_W4F7R4L1",
                window_digest = "e8b24e3acfc1c246724050d01c28b6c0"
                "f65499375656234950f7c0f2b24058f1",
                y_m = (2500.0, 7500.0)
            )
        ),
        Pick(
            reason = "The longest fireline in the dataset, 4 km, under the sample's "
            "sounding and fuel at a wind of 4 m/s",
            window = Sample(
                burning_m2 = (2622400.0, 2918400.0),
                digest     = "18d31b8219b09ccb37222e049ab565d2"
                "1516a42a783169577b51acb5e4c5b4c9",
                file          = Path("wrf_W4F7R4L4.nc"),
                hottest_k     = 325.7,
                simulation    = "wrfout_W4F7R4L4",
                window_digest = "d777c15b53b3f8333c17fadd8f19a7e2"
                "b494bad43a0741edab6721a3e5bd6293",
                y_m = (1500.0, 8500.0)
            )
        )
    )
    """
    The windows no setting is chosen on, each keeping the sample's snapshots
    and columns and the rows from 2,500 to 7,500 m north, or from 1,500 to
    8,500 m around the 4 km fireline, so each holds the roost's disk about
    its front's head.
    """

    sample: Sample = Sample()
    """
    The sample, which the settings are chosen on beside the parametric
    threat.
    """

    @property
    def sets(self) -> dict[str, tuple[Sample, ...]]:
        """
        Groups every window cut from the dataset by the set holding
        it, `chosen` for the sample and `held out` for each window of
        `held_out`.
        """
        return {"chosen": (self.sample,), "held out": tuple(self.windows.values())}

    @property
    def windows(self) -> dict[str, Sample]:
        """
        Reads the window of each pick of `held_out` by the simulation it is
        cut from, in the order the picks are declared.
        """
        return {pick.window.simulation: pick.window for pick in self.held_out}

    def chosen(self, simulation: Path | None, *, root: Path) -> Path | None:
        """
        Passes on the output a setting may be chosen on, `None` standing for
        the parametric threat, once `holding` finds no held-out window in
        the file at `simulation` under `root`.

        Returns:
            `simulation`, unchanged.

        Raises:
            ValueError: Where the file holds a held-out window, naming the
                        simulation that window is cut from.
        """
        if simulation is None:
            return None

        if held := self.holding(root / simulation):
            raise ValueError(
                f"`{simulation}` is held out, so no setting is chosen on it, as it "
                f"holds the window cut from {', '.join(f'`{name}`' for name in held)}. "
                f"Choose one on the parametric threat or on `{self.sample.path}`"
            )

        return simulation

    def cut_from(self, source: str) -> Sample:
        """
        Finds the held-out window cut from the output `source` names, a path
        or an address.

        Raises:
            ValueError: Where no held-out window is cut from that output,
                        naming each output one is cut from.
        """
        if (name := output_name(source)) not in self.windows:
            raise ValueError(
                f"`{name}` is not an output a held-out window is cut from, which "
                f"are {', '.join(f'`{held}`' for held in self.windows)}"
            )

        return self.windows[name]

    def holding(self, path: Path) -> list[str]:
        """
        Finds the held-out windows the file at `path` holds, by the first of
        these that names any:

        - Its name or the name of the file a link at `path` resolves to,
          matching a window's file or naming its simulation, in any case and
          in whichever folder it sits
        - Its `source` attribute naming a window's simulation, in any case
          and however it is punctuated, where it holds several strings
          read one by one or as each run of neighboring strings joined
          together, so a name split across several of them counts even
          beside other strings
        - Its SHA-256 digest, which a renamed copy or a link keeps

        Returns:
            The simulation each window is cut from, in the order the picks
            are declared, and none where no file stands at `path`.
        """
        windows = self.windows.values()
        names   = {path.name.casefold(), path.resolve().name.casefold()}
        if named := [
            window.simulation
            for window in windows
            if window.file.name.casefold() in names or window.named_in(" ".join(names))
        ]:
            return named
        if not path.is_file():
            return []

        with open_dataset(path, engine="netcdf4") as opened:
            strings = list(map(str, atleast_1d(opened.attrs.get("source", ""))))
        runs = {
            "".join(strings[start:stop])
            for start, stop in combinations(range(len(strings) + 1), 2)
        }
        if attributed := [
            window.simulation
            for window in windows
            if any(window.named_in(run) for run in runs)
        ]:
            return attributed

        with path.open("rb") as file:
            digest = file_digest(file, "sha256").hexdigest()
        return [window.simulation for window in windows if window.digest == digest]

    @model_validator(mode="after")
    def spanned(self) -> Self:
        """
        Holds the held-out windows apart from the sample and from each
        other, and holds the set to the span it is picked for, meaning the
        lowest and the highest wind of `winds_m_s`, two soundings or more,
        and two fireline lengths or more.

        Raises:
            ValueError: Where a window shares its simulation or its file
                        with the sample or with another window, or the set
                        misses a part of that span, naming each failure.
        """
        windows    = [pick.window for pick in self.held_out]
        conditions = [window.conditions for window in windows]
        winds      = {held.wind_m_s for held in conditions}
        failures   = [
            message
            for message, failed in {
                "cuts a window from the sample's own simulation, "
                f"`{self.sample.simulation}`": self.sample.simulation in self.windows,

                "cuts two windows from one simulation": len(self.windows) < len(
                    windows
                ),

                "writes two windows to one file": len(
                    {window.file for window in (self.sample, *windows)}
                ) <= len(windows),

                f"spans winds of {sorted(winds)} m/s, missing the dataset's lowest or "
                f"highest, {self.winds_m_s[0]:g} and {self.winds_m_s[1]:g} m/s": not winds.issuperset(
                    self.winds_m_s
                ),

                "spans fewer than two soundings": len(
                    {held.sounding for held in conditions}
                ) < 2,

                "spans fewer than two fireline lengths": len(
                    {held.fireline_km for held in conditions}
                ) < 2
            }.items()
            if failed
        ]
        if failures:
            raise ValueError(f"The held-out set {', and '.join(failures)}")

        return self


def documented[Kind: type[Module]](kind: Kind) -> Kind:
    """
    Sets the `doc` of each field `kind` declares to the docstring beneath
    it, which cyclopts renders as the field's flag help and Pydantic as
    its description.

    The docstring is read from the class's source with its indentation
    removed, since docstring_parser 0.18.0, which cyclopts reads a
    dataclass's attribute docstrings through, keeps each one's leading
    newline and indentation, which the help then renders as a code block.
    """
    body = parse(dedent(getsource(kind))).body[0].body
    docs = {
        line.target.id: cleandoc(after.value.value)
        for line, after in zip(body, body[1:], strict=False)
        if isinstance(line, AnnAssign)
        and isinstance(after, Expr)
        and isinstance(after.value, Constant)
    }
    for declared in fields(kind):
        declared.doc = docs.get(declared.name, declared.doc)

    return kind


def output_name(source: str) -> str:
    """
    Reads the name of the output `source` names, the last part of a path or
    of the path of an HTTP or HTTPS address.
    """
    address = urlsplit(source)
    if address.scheme in ("http", "https"):
        return PurePosixPath(address.path).name

    return Path(source).name
