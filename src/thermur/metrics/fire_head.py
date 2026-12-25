"""
Holds `FireHead`, the flight the roost and the launch make where the
sample's fire front arrives mid-flight, beside the scores read off the air
each drone flew through, which the `fire_head` step reads.
"""

from dataclasses import replace
from jax         import jit, vmap
from numpy       import asarray, inf, ndarray, quantile, where
from pydantic    import BaseModel
from xarray      import DataArray, Dataset, concat

from thermur.controller.schemas import Composite
from thermur.environment.air    import Air
from thermur.metrics.flight     import Flight
from thermur.metrics.schemas    import Plan


class FireHead(BaseModel, extra="forbid", frozen=True, use_attribute_docstrings=True):
    """
    The flight of the sample with the roost's disk and the launch centered
    where its fire front arrives 60 s into a flight of 120 s, flown through
    the fire's air and through the same winds with no fire, both paths
    scored in the fire's air over the drone-time inside the band it is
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
            flown through, either `fire` or `quiet`.

        Raises:
            ValueError: Where `center_m` falls outside the ground `air`
                        covers, past which `Air.sampled` holds the edge's
                        values.
        """
        east, north = (
            (
                air.origin[axis],
                air.origin[axis]
                + air.spacing[axis] * (air.channels.shape[axis + 1] - 1)
            )
            for axis in (3, 2)
        )
        if not all(
            low <= point <= high
            for point, (low, high) in zip(self.center_m, (east, north), strict=True)
        ):
            raise ValueError(
                f"The fire head at {self.center_m} m falls outside the air, which "
                f"covers {east} m east and {north} m north, so set `simulation` to "
                "the sample"
            )

        launch  = self.plan_at(plan)
        housing = self.composite_at(composite)
        return concat(
            [
                self.scored(air, Flight.flown(sky, housing, launch))
                for sky in (air, quiet)
            ],
            DataArray(["fire", "quiet"], dims="air")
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
        to the next, and a drone above the top of the band `air` holds
        counted as outside the data in `outside_share`, where `Air.sampled`
        would hold the band's edge values, and left out of every other
        score.

        Returns:
            By seed, and by drone where noted:

            - `dose_k_s`, `(seed, drone)`: the excess over the ambient profile
              summed over the flight, in kelvin-seconds
            - `dose_p90_k_s`: the 90th percentile of the dose across drones
            - `dose_spread_k_s`, `(quantile,)`: the median, the 90th
              percentile, and the largest dose across drones and seeds
            - `heat_k`: the mean excess over drone-time, in kelvin
            - `hot_s`, `(seed, drone)`: the seconds in air warmer than
              `warm_k`
            - `hot_share`: the share of drones that ever fly there
            - `hottest_k`: the warmest air any drone read, in kelvin
            - `largest_share`: the share of drones in the largest group at
              the flight's end
            - `outside_share`: the share of drone-time above the band
            - `polarization`: the mean over the settled frames
            - `rising_share`: the share of drone-time in air rising faster
              than the plant's descent bound
        """
        read     = self.read(air, flight)
        frame_s  = flight.plan.frame_s
        top      = air.origin[1] + air.spacing[1] * (air.channels.shape[2] - 1)
        inside   = asarray(flight.frames.positions)[..., 2] <= top
        measured = inside.sum((1, 2)).clip(1)
        excess   = where(inside, read["excess"], 0.0)
        dose     = excess.sum(1) * frame_s
        hot      = (read["temperature"] > self.warm_k) & inside
        rising   = (read["w"] > flight.composite.plant.descent_m_s) & inside
        return Dataset(
            {
                "dose_k_s"        : (("seed", "drone"), dose),
                "dose_p90_k_s"    : ("seed", quantile(dose, 0.9, axis=1)),
                "dose_spread_k_s" : DataArray(dose, dims=("seed", "drone")).quantile(
                    (0.5, 0.9, 1.0)
                ),
                "heat_k"          : ("seed", excess.sum((1, 2)) / measured),
                "hot_s"           : (("seed", "drone"), hot.sum(1) * frame_s),
                "hot_share"       : ("seed", hot.any(1).mean(1)),
                "hottest_k"       : (
                    "seed",
                    where(inside, read["temperature"], -inf).max((1, 2))
                ),
                "largest_share"   : ("seed", flight.largest_share),
                "outside_share"   : ("seed", 1 - inside.mean((1, 2))),
                "polarization"    : ("seed", flight.polarization),
                "rising_share"    : ("seed", rising.sum((1, 2)) / measured)
            }
        )
