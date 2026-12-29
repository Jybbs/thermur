"""
Holds `FireHead`, the flight the roost and the launch make where the
sample's fire front arrives mid-flight, beside the scores read off the air
each drone flew through, which the `fire_head` step reads.
"""

from dataclasses import replace
from jax         import jit, vmap
from numpy       import asarray, broadcast_to, concatenate, isfinite, ndarray, sqrt, stack
from pydantic    import BaseModel
from xarray      import DataArray, Dataset, concat

from thermur.controller.schemas import Composite
from thermur.environment.air    import Air
from thermur.metrics.flight     import Flight
from thermur.metrics.schemas    import Plan
from thermur.metrics.trials     import summarized


class FireHead(BaseModel, extra="forbid", frozen=True, use_attribute_docstrings=True):
    """
    The flight of the sample with the roost's disk and the launch centered
    where its fire front arrives 60 s into a flight of 120 s, flown through
    the fire's air and through the same winds with no fire, both paths
    scored in the fire's air over the drone-time inside the grid it is
    regridded onto.
    """

    center_m: tuple[float, float] = (1700.0, 5460.0)
    """
    The east and north of the roost's center and of the launch's, in meters,
    where the sample's front arrives mid-flight.
    """

    warm_k: float = 323.15
    """
    The temperature of air a drone flies too warm in, in kelvin, 50 °C, the
    warmest operating temperature of the DJI Matrice 350 RTK
    (https://enterprise.dji.com/matrice-350-rtk/specs).
    """

    def bounded(self, air: Air, descent_m_s: float) -> Air:
        """
        Lowers the temperature of `air` by `warm_k`, at the precision the
        grid holds its values in, and adds the `lift` channel `Air.lifted`
        lays out past `descent_m_s`, the one an updraft slot reads, so
        a reading of either above zero is past its bound. The weights
        `Air.sampled` interpolates with are never negative, so a reading
        rises above zero only where a value of the grid around the drone
        does, whereas a reading of air holding a bound everywhere rounds
        past it.
        """
        return replace(
            air,
            channels = air.channels
            - asarray(
                [self.warm_k if name == "temperature" else 0.0 for name in air.names],
                dtype = air.channels.dtype
            )[:, None, None, None, None]
        ).lifted(descent_m_s)

    def checked(self, air: Air):
        """
        Checks that `air` holds each channel `scored` reads and that
        `center_m` falls inside the ground it covers.

        Raises:
            ValueError: Where `air` holds no excess temperature,
                        temperature, or upward wind, as `Air.still` holds no
                        temperature, or where `center_m` falls outside its
                        ground, past which `Air.sampled` holds the edge's
                        values.
        """
        if missing := [
            name for name in ("excess", "temperature", "w") if name not in air.names
        ]:
            raise ValueError(
                f"The air holds no {missing} channel to score the fire head in, so "
                "fly it through a WRF-SFIRE output or the parametric threat"
            )

        _, _, north, east = air.extent
        if not all(
            low <= point <= high
            for point, (low, high) in zip(self.center_m, (east, north), strict=True)
        ):
            raise ValueError(
                f"The fire head at {self.center_m} m falls outside the air, which "
                f"covers {east} m east and {north} m north, so set `simulation` to "
                "the sample"
            )

    def composite_at(self, composite: Composite) -> Composite:
        """
        Moves the roost's disk to `center_m`.
        """
        return replace(
            composite,
            roost = replace(composite.roost, center_m=self.center_m)
        )

    def flown(
        self,
        air       : Air,
        composite : Composite,
        plan      : Plan,
        quiet     : Air
    ) -> Dataset:
        """
        Flies the flock from the launch at `center_m` through `air` and
        through `quiet`, the same winds with no fire, over the same seeds,
        and scores both paths in `air`, so the two differ by the heat that
        flying through the fire's air spares.

        Returns:
            The scores `scored` lays out, by `air`, the air each path was
            flown through, either `fire` or `quiet`, beside `lowers_heat`,
            whether the fire path's 90th percentile dose falls below the
            no-fire path's by more than the standard error of the two means
            across seeds.

        Raises:
            ValueError: Where `checked` finds `center_m` outside `air`.
        """
        self.checked(air)
        launch  = self.plan_at(plan)
        housing = self.composite_at(composite)
        scores  = concat(
            [
                self.scored(air, Flight.flown(sky, housing, launch))
                for sky in (air, quiet)
            ],
            DataArray(["fire", "quiet"], dims="air")
        )
        return scores.assign(lowers_heat=self.lowers_heat(scores))

    def lowers_heat(self, scores: Dataset) -> bool:
        """
        Checks whether the fire path's mean 90th percentile dose across
        seeds falls below the no-fire path's by more than the standard error
        of the two means across seeds.

        Needs at least two seeds on which both paths measured the dose, and
        only those seeds enter the two means and their errors.
        """
        dose   = scores["dose_p90_k_s"].sel(air=["fire", "quiet"])
        paired = isfinite(dose).all("air")
        if int(paired.sum("seed")) < 2:
            return False

        summary = summarized(dose.where(paired))
        mean    = summary["mean"]
        error   = summary["error"]
        margin  = sqrt(error.sel(air="fire") ** 2 + error.sel(air="quiet") ** 2)
        return bool(mean.sel(air="quiet") - mean.sel(air="fire") > margin)

    def past(self, air: Air, flight: Flight) -> DataArray:
        """
        Marks where each drone in each kept frame lies past the grid `air`
        holds, by `axis`, each of `Air.axes`, and by `side`, `under` the
        grid's first point along the axis or `over` its last, the frame's
        time read at the precision of the positions, as `Air.sampled` reads
        it.

        Returns:
            The marks, `(seed, frame, drone, axis, side)`.
        """
        spots  = asarray(flight.frames.positions)
        edges  = asarray(air.extent).T
        points = concatenate(
            [
                broadcast_to(
                    flight.plan.times.astype(spots.dtype)[:, None, None],
                    (*spots.shape[:-1], 1)
                ),
                spots[..., ::-1]
            ],
            axis = -1
        )
        return DataArray(
            stack([points < edges[0], points > edges[1]], axis=-1),
            coords = {"axis": list(Air.axes), "side": ["under", "over"]},
            dims   = ("seed", "frame", "drone", "axis", "side")
        )

    def plan_at(self, plan: Plan) -> Plan:
        """
        Moves the launch's center to `center_m`, at the height it holds.
        """
        return plan.changed(center_m=(*self.center_m, plan.center_m[2]))

    def read(self, air: Air, flight: Flight) -> dict[str, ndarray]:
        """
        Reads every channel of `air` at each drone's position in each kept
        frame, at the frame's time, each `(n_seeds, n_frames, n_drones)`.
        """
        return {
            name: asarray(channel)
            for name, channel in jit(
                vmap(vmap(air.sampled, in_axes=(0, 0)), in_axes=(0, None))
            )(flight.frames.positions, flight.plan.times).items()
        }

    def scored(self, air: Air, flight: Flight) -> Dataset:
        """
        Scores a flight through `air`, each frame standing for the seconds
        to the next. A drone past the grid `air` holds, in time, height,
        northing, or easting, where `Air.sampled` would hold the grid's
        edge values, counts as outside the data in `outside_share` and is
        left out of every other score of the air. A score with no drone-time
        inside the grid to read is `nan`, which a mean across seeds skips.

        Returns:
            By seed, and by drone where noted:

            - `beyond_share`, `(seed, axis, side)`: the share of drone-time
              `past` marks past each edge of the grid
            - `dose_k_s`, `(seed, drone)`: the excess over the ambient profile
              summed over the drone's time inside the grid, in
              kelvin-seconds
            - `dose_p90_k_s`: the 90th percentile of the dose across the
              drones that were ever inside the grid
            - `dose_spread_k_s`, `(quantile,)`: the median, the 90th
              percentile, and the largest dose across those drones and the
              seeds
            - `heat_k`: the mean excess over the drone-time inside the grid,
              in kelvin
            - `hot_s`, `(seed, drone)`: the seconds in air warmer than
              `warm_k`
            - `hot_share`: the share of the drones ever inside the grid that
              ever fly there
            - `hottest_k`: the warmest air any drone read, in kelvin
            - `largest_share`: the share of drones in the largest group at
              the flight's end
            - `outside_share`: the share of drone-time past any edge of the
              grid
            - `polarization`: the mean over the settled frames
            - `rising_share`: the share of the drone-time inside the grid in
              air rising faster than the plant's descent bound
        """
        past    = self.past(air, flight)
        inside  = ~past.any(("axis", "side"))
        seen    = inside.any("frame")
        frame_s = flight.plan.frame_s
        read    = {
            name: DataArray(reading, dims=inside.dims).where(inside)
            for name, reading in self.read(
                self.bounded(air, flight.composite.plant.descent_m_s),
                flight
            ).items()
        }
        dose = read["excess"].sum("frame", min_count=1) * frame_s
        hot  = read["temperature"] > 0
        # `quantile` warns of a slice holding no dose, so one is filled, then emptied.
        reached = seen.any("drone")
        return Dataset(
            {
                "beyond_share" : past.mean(("frame", "drone")),
                "dose_k_s"     : dose,
                "dose_p90_k_s" : (
                    dose.where(reached, 0.0)
                        .quantile(0.9, "drone")
                        .drop_vars("quantile")
                        .where(reached)
                ),
                "dose_spread_k_s": (
                    dose.where(reached.any(), 0.0)
                        .quantile((0.5, 0.9, 1.0))
                        .where(reached.any())
                ),
                "heat_k"    : read["excess"].mean(("frame", "drone")),
                "hot_s"     : (hot.sum("frame") * frame_s).where(seen),
                "hot_share" : (
                    hot.any("frame")
                       .where(seen)
                       .mean("drone")
                ),
                "hottest_k"     : self.warm_k
                + read["temperature"].max(("frame", "drone")),
                "largest_share" : ("seed", flight.largest_share),
                "outside_share" : 1 - inside.mean(("frame", "drone")),
                "polarization"  : ("seed", flight.polarization),
                "rising_share"  : (
                    (read["lift"] > 0)
                    .where(inside)
                    .mean(("frame", "drone"))
                )
            }
        )
