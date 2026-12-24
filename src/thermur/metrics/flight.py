"""
Holds `Flight`, a `lax.scan` over diffrax's `Euler().step` flying one
flock per seed, beside each statistic its frames give, which the `flight`,
`frames`, `statistics`, and `sweep` steps and `thermur fly` read.
"""

from collections.abc import Callable, Iterable, Iterator
from diffrax         import AbstractPath, ControlTerm, Euler, MultiTerm, ODETerm, VirtualBrownianTree
from emcee.autocorr  import auto_window, function_1d
from equinox         import Module, field, filter_jit, tree_at
from jax             import Array, lax, numpy as jnp, tree, vmap
from jax.numpy       import cross, where
from jax.random      import fold_in, key as seeded, split
from numpy           import (
    angle,
    arange,
    arccos,
    argmax,
    argsort,
    array,
    array_split,
    asarray,
    bincount,
    clip,
    concatenate,
    cross as np_cross,
    cumsum,
    diff,
    divide,
    einsum,
    exp,
    fft,
    finfo,
    flatnonzero,
    full,
    gradient,
    histogram,
    hypot,
    inf,
    interp,
    isfinite,
    isin,
    linalg,
    linspace,
    log,
    maximum,
    minimum,
    nan,
    ndarray,
    newaxis,
    nextafter,
    ones,
    percentile,
    pi,
    repeat,
    sign,
    sort,
    sqrt,
    stack,
    take_along_axis,
    unique,
    where as np_where,
    zeros
)
from numpy.random           import Generator, SeedSequence, default_rng
from scipy.ndimage          import uniform_filter1d
from scipy.signal           import find_peaks, peak_widths
from scipy.sparse.csgraph   import connected_components
from scipy.spatial          import ConvexHull, Delaunay, KDTree, QhullError
from scipy.spatial.distance import cdist, pdist
from scipy.stats            import linregress
from typing                 import Self
from xarray                 import Dataset

from thermur.controller.components import Projection
from thermur.controller.schemas    import (
    Alarm,
    Composite,
    Flock,
    Inbox,
    Observation,
    SKY_RAYS,
    across,
    nearest,
    unit
)
from thermur.environment.air import Air
from thermur.metrics.schemas import Plan

CHUNK_S = 10.0
"""
The seconds of flight each chunk of `Flight.flown` covers between two
progress lines, a length chosen for output cadence, whose frames differ
from a single pass only by float rounding.
"""


CLOUD_BLOCK = 128
"""
The most drones in one block of distances or optical depths.
"""


EULER = Euler()
"""
The stateless solver shared across flights. Loading Diffrax registers
new JAX tracing options, so load it before tracing the first batch.
"""


FACE_PAIRS = 65_536
"""
The most point and triangle pairs per candidate batch after the first
distance estimate, or one point against every triangle where the surface
itself exceeds this budget.
"""


RANK_BATCH = 25
"""
The number of frames queried together for neighbor retention and the
interval in frames between reports on long rank and speed measurements.
"""


type State = tuple[Flock, Inbox, Flock, Turn]


class Turn(Module):
    """
    The initiating drones and their flock at the step that starts the turn.
    """

    initiators : Array
    positions  : Array
    reference  : Array
    step       : Array


class Flight(Module):
    """
    The kept frames of one flock per seed, `(n_seeds, n_frames, n_drones,
    3)`, beside the composite and the plan that flew them, and under a plan
    setting a turn, the frames of the same flocks flown with no turn.

    Each statistic reads the frames on the host, one value per seed unless
    it says otherwise.
    """

    composite: Composite
    """
    The slots the flight flew under.
    """

    frames: Flock
    """
    The flock at each kept frame.
    """

    plan: Plan = field(static=True)
    """
    The plan the flight flew to.
    """

    turn: Turn | None = None
    """
    The turn at onset for each seed, before the initiating commands change.
    """

    unturned: Flock | None = None
    """
    The flock at each kept frame flown from the same launch, Brownian path,
    and radio draws with the initiating flank left unturned, or `None`
    under a plan setting no turn.
    """

    @property
    def alarmed(self) -> ndarray:
        """
        Marks the frames where any drone is alarmed or firing, by seed.
        """
        state = asarray(self.frames.alarms)[..., 0]
        return ((state == Alarm.ALARMED) | (state == Alarm.FIRING)).any(-1)

    @property
    def alignment_by_distance(self) -> ndarray:
        """
        Averages the dot product of a drone's heading and each neighbor's
        by the neighbor's distance, over the last frames, in the bins of
        `bins`, `(n_seeds, n_bins)`, a bin holding no neighbor reading zero.
        """
        return stack(
            [
                histogram(apart, self.bins, weights=product)[0]
                / clip(histogram(apart, self.bins)[0], 1, None)
                for apart, product in zip(*self.neighbor_pairs, strict=True)
            ]
        )

    @property
    def alignment_by_rank(self) -> ndarray:
        """
        Averages the dot product of a drone's heading and each neighbor's by
        the neighbor's rank, over the last frames, `(n_seeds, n_neighbors)`.
        """
        return self.neighbor_pairs[1].mean((1, 2))

    @property
    def aspect_ratio(self) -> ndarray:
        """
        Averages the ratio of the flock's longest axis to its thinnest over
        the settled frames.
        """
        return asarray(self.settled.aspect_ratios)[..., -1].mean(1)

    @property
    def autocorrelation_s(self) -> ndarray:
        """
        Reads the integrated autocorrelation time of each drone's heading
        relative to the flock's as emcee's `integrated_time` does, averaging
        `function_1d` over each component of each drone's heading as a
        walker before `integrated` sums it, in seconds.
        """
        headings = asarray(self.settled.headings)
        return asarray(
            [
                integrated(
                    curve = asarray(
                        [function_1d(series) for series in seed.reshape(
                            len(seed),
                            -1
                        ).T]
                    ).mean(0),
                    step = self.plan.frame_s
                )
                for seed in headings - headings.mean(2, keepdims=True)
            ]
        )

    @property
    def axes(self) -> tuple[str, ...]:
        """
        Names the dimensions of a frame's positions or velocities.
        """
        return ("seed", "time", "drone", "axis")

    @property
    def bins(self) -> ndarray:
        """
        Lays the edges of the distances the statistics bin out, to four
        times `spacing_m`, in meters.
        """
        return linspace(0.0, 4 * self.plan.spacing_m, 33)

    @property
    def border_density(self) -> ndarray:
        """
        Divides the density of the drones on the border of the flock's
        α-shape at `reach_m` by that of the drones inside it, each from the
        cube of its nearest-neighbor distance, which holds a border drone's
        reading free of the empty space beyond the border, over the last
        frames, `nan` for a seed any of whose last frames holds no drone
        inside the shape.
        """
        return asarray(
            [
                [
                    ratio_on_border(cloud, self.reach_m, spacing)
                    for cloud, spacing in zip(frames, spacings, strict=True)
                ]
                for frames, spacings in zip(
                    asarray(self.last.positions),
                    self.neighbor_pairs[0][..., 0],
                    strict = True
                )
            ]
        ).mean(1)

    @property
    def centers(self) -> ndarray:
        """
        Finds the center of each bin `bins` lays out, in meters.
        """
        return (self.bins[1:] + self.bins[:-1]) / 2

    @property
    def connected(self) -> ndarray:
        """
        Divides the largest group the radio graph of the last frame splits
        into, two drones joined where they sit within the radio's `range_m`,
        by the flock's size.
        """
        return asarray(
            [
                bincount(grouped(cloud, self.composite.radio.range_m)).max()
                / len(cloud)
                for cloud in asarray(self.frames.positions)[:, -1]
            ]
        )

    @property
    def dataset(self) -> Dataset:
        """
        Lays the kept frames out as the table a recorded run saves, with the
        time of each frame in seconds.
        """
        return Dataset(
            {
                "positions"  : (self.axes, asarray(self.frames.positions)),
                "velocities" : (self.axes, asarray(self.frames.velocities))
            },
            coords = {"time": self.plan.times}
        )

    @property
    def equal_radius_cv(self) -> ndarray:
        """
        Computes the coefficient of variation of per-drone turning radii
        across non-initiating drones that rotate through at least a quarter
        of the turn, near zero for equal-radius turning and large for
        parallel-path rotation, `nan` for a plan with no turn or too few
        turning drones.
        """
        if self.turn is None:
            return full(self.plan.seeds, nan)

        return asarray(
            [
                turning_radius_cv(
                    initiators = mask,
                    plan       = self.plan,
                    rotation   = rotation,
                    velocities = velocities
                )
                for mask, _, rotation, velocities in self.turns()
            ]
        )

    @property
    def fragments(self) -> ndarray:
        """
        Counts the groups the last frame splits into.
        """
        return asarray([labels.max() + 1 for labels in self.groups], dtype=float)

    @property
    def giant_fraction(self) -> ndarray:
        """
        Divides the size of the largest connected component of the last
        frame, under `reach_m`, by the flock's size.
        """
        return asarray(
            [
                bincount(labels).max() / len(labels) if len(labels) else 0.0
                for labels in self.groups
            ],
            dtype = float
        )

    @property
    def group_aspect_ratios(self) -> ndarray:
        """
        Averages the shape of the largest group each frame splits into over
        the frames `Plan.shape_frames` picks, `(n_seeds, 3)`, as the length
        of each axis over the thinnest's.
        """
        return asarray(
            [
                [
                    self.largest(frame, seed).aspect_ratios
                    for frame in self.plan.shape_frames
                ]
                for seed in range(self.plan.seeds)
            ]
        ).mean(1)

    @property
    def group_speed_m_s(self) -> ndarray:
        """
        Averages the flock's mean speed through the air over the settled
        frames, in meters per second.
        """
        return linalg.norm(asarray(self.settled.velocities), axis=-1).mean((1, 2))

    @property
    def groups(self) -> list[ndarray]:
        """
        Labels the group each drone of the last frame flies in, one row
        per seed.
        """
        return [
            grouped(cloud, self.reach_m)
            for cloud in asarray(self.frames.positions)[:, -1]
        ]

    @property
    def last(self) -> Flock:
        """
        Keeps the last ten frames, which the neighbor statistics read.
        """
        return tree.map(lambda array: array[:, -10:], self.frames)

    @property
    def middle_aspect_ratio(self) -> ndarray:
        """
        Averages the ratio of the flock's middle axis to its thinnest over
        the settled frames.
        """
        return asarray(self.settled.aspect_ratios)[..., 1].mean(1)

    @property
    def neighbor_pairs(self) -> tuple[ndarray, ndarray]:
        """
        Queries each drone's neighbors over the last frames.

        Returns:
            Each neighbor's distance and the dot product of its heading with
            the drone's, each `(n_seeds, n_frames, n_drones, n_neighbors)`.
        """
        positions = asarray(self.last.positions)
        headings  = asarray(self.last.headings)
        indices   = nearest(self.plan.neighbors, positions)[..., newaxis]
        spots     = take_along_axis(positions[..., newaxis, :, :], indices, axis=-2)
        others    = take_along_axis(headings[..., newaxis, :, :], indices, axis=-2)
        return (
            linalg.norm(spots - positions[..., newaxis, :], axis=-1),
            einsum("...d,...rd->...r", headings, others)
        )

    @property
    def peak(self) -> tuple[ndarray, ndarray]:
        """
        Finds the first peak of the pair distribution $g(r)$ over the last
        frames, which divides the histogram of the pair distances by the
        volume of each shell.

        Returns:
            The distance of each seed's peak, in meters, and its height over
            the mean of the distribution, both `nan` for a distribution with no
            peak.
        """
        centers = self.centers
        peaks   = []
        for frames in asarray(self.last.positions):
            pairs = zeros(centers.size, dtype=int)
            for cloud in frames:
                pairs += pair_counts(self.bins, cloud)
            shape = pairs / centers**2
            found = find_peaks(shape)[0]
            peaks.append(
                (centers[found[0]], shape[found[0]] / shape.mean())
                if found.size else (nan, nan)
            )

        return tuple(asarray(peaks).T)

    @property
    def polarization(self) -> ndarray:
        """
        Averages the flock's polarization over the settled frames.
        """
        return asarray(self.settled.polarization).mean(1)

    @property
    def ranked(self) -> dict[str, tuple[tuple[str, str], ndarray]]:
        """
        Names each rank's two readings for both statistics tables, with the
        same group, border and frame of motion for the flock and null.
        """
        return {
            name: (("seed", "rank"), value)
            for name, value in zip(
                (
                    "neighbor_anisotropy", "neighbor_cosine_sq",
                    "uniform_anisotropy", "uniform_cosine_sq"
                ),
                self.anisotropy(uniform=None),
                strict = True
            )
        }

    @property
    def reach_m(self) -> float:
        """
        Triples `spacing_m`, the hop under which two drones fly in one group
        and the scale of the α-shape whose border `border_density` reads,
        so a gap narrower than the hop joining two drones is no gap in the
        flock, in meters.
        """
        return 3 * self.plan.spacing_m

    @property
    def rearrangement_s(self) -> ndarray:
        """
        Integrates the share of each drone's neighbors at the first settled
        frame still among its neighbors, above the share a random reshuffle
        leaves, over the window `integrated`'s estimator takes, the time
        over which the neighbors a drone reads rearrange, in seconds.
        """
        count = self.plan.neighbors
        if count == self.plan.drones - 1:
            return full(self.plan.seeds, nan)

        floor = count / (self.plan.drones - 1)
        times = []
        for positions in asarray(self.settled.positions):
            first  = None
            stayed = []
            for start in range(0, len(positions), RANK_BATCH):
                found = nearest(count, positions[start:start + RANK_BATCH])
                if first is None:
                    first = found[0, :, newaxis, :].copy()
                stayed.append((found[..., newaxis] == first).any(-2).mean((-2, -1)))
            curve = (concatenate(stayed) - floor) / (1 - floor)
            times.append(integrated(curve, self.plan.frame_s))

        return asarray(times)

    @property
    def settled(self) -> Flock:
        """
        Leaves out the frames before `settled_s`.
        """
        first = self.plan.framed(self.plan.settled_s)
        return tree.map(lambda array: array[:, first:], self.frames)

    @property
    def shares(self) -> ndarray:
        """
        Lays the edges of the distances the speed correlation bins out, as
        shares of the flock's extent.
        """
        return linspace(0.0, 1.0, self.bins.size)

    @property
    def sky_visibility(self) -> ndarray:
        """
        Averages the mean unoccluded sky fraction over the 64-direction
        Fibonacci sphere across every drone in the flock over the last
        frames, evaluating Beer-Lambert optical depth at the scaled
        silhouette reference radius.
        """
        cohesion  = self.composite.cohesion
        reference = (
            cohesion if isinstance(cohesion, Projection)
            else Projection().scaled(self.plan.similarity)
        )
        return asarray(
            [
                [
                    mean_sky_visibility(
                        cloud         = cloud,
                        opacity_scale = reference.opacity_scale,
                        radius_m      = reference.radius_m
                    )
                    for cloud in frames
                ]
                for frames in asarray(self.last.positions)
            ]
        ).mean(1)

    @property
    def spacing_m(self) -> ndarray:
        """
        Averages each drone's distance to its nearest neighbor over the last
        frames, in meters.
        """
        return self.neighbor_pairs[0][..., 0].mean((1, 2))

    @property
    def spectral_peak_hz(self) -> ndarray:
        """
        Finds the frequency at which the spontaneous correlation
        $C(k,\\omega)$ of the velocity fluctuations peaks, at the smallest
        wave vector along the flock's mean heading the flock's own length
        resolves, after removing each mode's time mean, so the peak is the
        lowest frequency the flight resolves where the fluctuations relax
        with no wave.
        """
        flock      = self.settled
        velocities = asarray(flock.velocities)
        positions  = asarray(flock.positions)
        along      = einsum(
            "sfnd,sd->sfn",
            positions - positions.mean(2, keepdims=True),
            asarray(unit(velocities.mean((1, 2))))
        )
        modes = (
            (velocities - velocities.mean(2, keepdims=True))
            * exp(
                2j * pi * along / (4 * along.std((1, 2), keepdims=True))
            )[..., newaxis]
        ).mean(2)
        amplitudes = linalg.norm(
            fft.fft(modes - modes.mean(1, keepdims=True), axis=1),
            axis = -1
        )
        return abs(
            fft.fftfreq(amplitudes.shape[1], self.plan.frame_s)[argmax(
                amplitudes,
                axis = 1
            )]
        )

    @property
    def speed_correlation(self) -> Dataset:
        """
        Reads the correlation $C_{sp}(r)$ of the drones' speed fluctuations
        through the air at each frame `Plan.shape_frames` picks, through
        `correlated`, over the bins `shares` lays out across the extent.

        Returns:
            By seed, the curve averaged over the frames by the share of the
            extent at each bin's center, and over the frames the extent,
            the largest distance between two drones, in meters, and the
            first zero of the curve over the extent, `nan` for a seed whose
            curve stays positive throughout.
        """
        picked = self.plan.shape_frames
        shares = self.shares
        rows   = []
        for seed, (clouds, speeds) in enumerate(
            zip(
                asarray(self.frames.positions),
                asarray(self.frames.velocities),
                strict = True
            )
        ):
            readings = []
            for index, frame in enumerate(picked, start=1):
                readings.append(
                    correlated(
                        cloud  = clouds[frame],
                        shares = shares,
                        speeds = linalg.norm(speeds[frame], axis=-1)
                    )
                )
                self.progress(index, seed, "correlated", len(picked))
            rows.append(readings)

        read    = asarray(rows, dtype=object)
        extents = read[..., 1].astype(float)
        return Dataset(
            {
                "extent_m": (("seed", "frame"), extents),

                "speed_correlation": (
                    ("seed", "frame", "share"),
                    stack(read[..., 0].tolist())
                ),

                "speed_correlation_ratio": (
                    ("seed", "frame"),
                    read[..., 2].astype(float) / extents
                )
            },
            coords = {"share": (shares[1:] + shares[:-1]) / 2}
        ).mean("frame")

    @property
    def statistics(self) -> Dataset:
        """
        Lays out every statistic the frames give as the table a recorded
        run saves, by seed, each distance bin at its center in multiples of
        the launch's `spacing_m`, so flights launched at different spacings
        share their bins.
        """
        return Dataset(
            {
                "alignment_by_distance" : (
                    ("seed", "distance"),
                    self.alignment_by_distance
                ),
                "alignment_by_rank"     : (("seed", "rank"), self.alignment_by_rank),
                **self.ranked,
                **{
                    name: ("seed", getattr(self, name))
                    for name in (
                        "aspect_ratio", "autocorrelation_s", "border_density",
                        "equal_radius_cv", "fragments", "giant_fraction",
                        "polarization", "sky_visibility", "spacing_m",
                        "spectral_peak_hz", "turn_rate_per_s"
                    )
                },
                **{
                    name: ("seed", value)
                    for name, value in zip(
                        ("peak_m", "peak_height", "turn_speed_m_s", "turn_reach"),
                        (*self.peak, *self.turn_response),
                        strict = True
                    )
                }
            },
            coords = {
                "distance" : self.centers / self.plan.spacing_m,
                "rank"     : arange(1, self.plan.neighbors + 1)
            }
        )

    @property
    def still_statistics(self) -> Dataset:
        """
        Lays out the statistics a flight through still air is set beside the
        starling and drone norms with, by seed, beside the speed correlation
        by the share of the flock's extent and the neighbors' anisotropy
        by rank, read on the flock and on points drawn uniformly inside
        its α-shape.
        """
        return self.speed_correlation.assign(
            self.ranked | {
                name: ("seed", getattr(self, name))
                for name in (
                    "aspect_ratio", "autocorrelation_s", "border_density", "connected",
                    "group_speed_m_s", "middle_aspect_ratio", "polarization",
                    "rearrangement_s", "spacing_m", "wave_speed_m_s"
                )
            }
        ).assign_coords(rank=arange(1, self.plan.neighbors + 1))

    @property
    def turn_rate_per_s(self) -> ndarray:
        """
        Counts the rate at which the flock's mean heading starts rotating
        faster than `turning_deg_s`.
        """
        plan   = self.plan
        window = plan.window
        mean   = asarray(unit(asarray(self.settled.headings).mean(2)))
        cosine = clip(einsum("sfd,sfd->sf", mean[:, window:], mean[:, :-window]), -1, 1)
        fast   = arccos(cosine) / plan.turning_window_s > plan.turning_rad_s
        starts = (diff(fast.astype(int), axis=1) == 1).sum(1)
        return starts / (fast.shape[1] * plan.frame_s)

    @property
    def turn_response(self) -> tuple[ndarray, ndarray]:
        """
        Reads how the initiating flank's inward turn reaches the flock,
        averaging the rotation of each non-initiating drone's heading away
        from its heading in the unturned flight over shells of equal count
        at growing distance from the initiating flank's centroid, which
        leaves out each drone's own noise and every rotation the turn did
        not cause.

        Returns:
            The speed of the response across the flock, from a line through
            each shell's distance against the first frame it has rotated
            through half the turn, in meters per second, and the farthest
            shell's peak rotation over the turn. Both are `nan` for a plan
            with no turn.
        """
        if self.turn is None:
            return (full(self.plan.seeds, nan),) * 2

        results = [
            response(
                distances  = linalg.norm(cloud - cloud[mask].mean(0), axis=-1),
                initiators = mask,
                plan       = self.plan,
                rotation   = rotation
            )
            for mask, cloud, rotation, _ in self.turns()
        ]
        return tuple(asarray(results).T)

    @property
    def wave_speed_m_s(self) -> ndarray:
        """
        Fits the speed at which the flock's fastest spontaneous turn over
        the settled frames crosses it, through `crossed`, `nan` for a seed
        whose drones all turn at once, in meters per second.
        """
        plan = self.plan
        return asarray(
            [
                crossed(
                    clouds     = clouds,
                    frame_s    = plan.frame_s,
                    reach_m    = self.reach_m,
                    velocities = flying,
                    window     = plan.window
                )
                for clouds, flying in zip(
                    asarray(self.settled.positions),
                    asarray(self.settled.velocities),
                    strict = True
                )
            ]
        )

    def anisotropy(self, uniform: bool | None = False) -> tuple[ndarray, ...]:
        """
        Pools the neighbors' directions in axes moving with the largest
        group at each settled frame `Plan.shape_frames` picks, counting a
        neighbor only where it sits nearer than the group's α-shape border.

        Args:
            uniform: Whether to read uniform points inside that border in
                     place of the group. With `None`, read both in one pass.

        Returns:
            The squared projection of the motion on the eigenvector of the
            smallest eigenvalue and the mean squared cosine with the motion,
            each `(n_seeds, n_neighbors)`, the flock first when reading both,
            with `nan` at a rank no frame counts a neighbor at.
        """
        modes = (False, True) if uniform is None else (uniform,)
        reads = []
        for seed, found in enumerate(self.settled_groups()):
            projected, cosine = pooled(
                samples = self.ranked_frames(found, modes, seed),
                shape   = (len(modes), self.plan.neighbors)
            )
            reads.append(
                stack([projected, cosine], axis=1).reshape(-1, self.plan.neighbors)
            )

        return tuple(stack(reads, axis=1))

    def drifts(self, air: Air, composite: Composite) -> Array:
        """
        Replays each frame but the last through `composite` at the frame's
        own time, every drone hearing the frame each other drone sent
        `delay_s` earlier from within the radio's `range_m` of it, with no
        packet lost, keeping each command's rate across the command, so the
        speed a flight holds enters no residual.

        Returns:
            The drift, `(n_seeds, n_frames - 1, n_drones, 3)`, in meters per
            second squared.
        """
        times = self.plan.times[:-1]
        late  = arange(times.size) - self.plan.framed(composite.radio.delay_s)

        def taken(indices: ndarray) -> Flock:
            """
            Reads the frames at `indices`, the first frame standing for any
            before it.
            """
            return tree.map(
                lambda leaf: asarray(leaf)[:, clip(indices, 0, None)],
                self.frames
            )

        return replayed(
            air       = air,
            composite = composite,
            cruise    = self.plan.cruise_m_s,
            neighbors = self.plan.neighbors,
            earlier   = taken(late - self.plan.framed(composite.lag_s)),
            current   = taken(arange(times.size)),
            sent      = taken(late),
            times     = times
        )

    def escape_statistics(self, air: Air, alarmed: ndarray) -> Dataset:
        """
        Scores each path against the same front and alarm window. A pulse
        starts when any drone fires after a quiet frame. A split adds a
        connected group since the previous frame. The radius of gyration
        reads compaction over the alarmed frames of the fire flight, with
        no value where the flock never alarms. Three more readings cover
        the flight itself: the excess over the ambient profile averaged over
        every drone and kept frame, the radius of gyration at the last kept
        frame, and the polarization averaged over the last 30 s.
        """
        positions = asarray(self.frames.positions)
        firing    = asarray(self.frames.alarms)[..., 0] == Alarm.FIRING
        pulses    = diff(firing.any(-1).astype(int), axis=1, prepend=0) > 0
        groups    = asarray(
            [
                [grouped(cloud, self.reach_m).max() + 1 for cloud in seed]
                for seed in positions
            ]
        )
        offsets = positions - positions.mean(2, keepdims=True)
        radii   = sqrt((offsets**2).sum(-1).mean(-1))
        late    = self.plan.times > self.plan.times[-1] - 30
        count   = alarmed.sum(-1)
        fronts  = asarray(
            [
                propagated(clouds, active, self.plan.frame_s)
                for clouds, active in zip(positions, firing, strict=True)
            ]
        )
        return self.exposure(air).assign(
            alarm_radius_m = (
                "seed",
                divide(
                    (radii * alarmed).sum(-1),
                    count,
                    out   = full(count.shape, nan),
                    where = count > 0
                )
            ),
            end_polarization = (
                "seed",
                asarray(self.frames.polarization)[:, late].mean(1)
            ),
            end_radius_m = ("seed", radii[:, -1]),
            excess_k     = (
                "seed",
                asarray(warmth(air, self.frames.positions, self.plan.times))
            ),
            firing_pulses   = ("seed", pulses.sum(-1)),
            front_r2        = ("seed", fronts[:, 1]),
            front_speed_m_s = ("seed", fronts[:, 0]),
            splits          = ("seed", diff(groups, axis=1).clip(0).sum(-1))
        )

    def exposure(self, air: Air) -> Dataset:
        """
        Reads the hottest air and the closest approach to burning ground by
        seed over the kept frames. Sample each path in the same `air` when
        comparing flights, including a path flown without fire cues.

        Before any cell burns, the front channel holds a clipped infinity. A
        distance beyond the grid diagonal cannot reach a burning cell on the
        grid, so it gives no approach.
        """
        hottest, closest = map(
            asarray,
            extremes(air, self.frames.positions, self.plan.times)
        )
        span = linalg.norm(
            (asarray(air.channels.shape[-2:]) - 1) * asarray(air.spacing[-2:])
        )
        # Allow for rounding the diagonal and interpolating in single precision.
        limit = span * (1 + finfo(air.channels.dtype).resolution)
        return Dataset(
            {
                "hottest_k" : ("seed", hottest),
                "closest_m" : ("seed", where(closest <= limit, closest, nan))
            }
        )

    @classmethod
    def flown(cls, air: Air, composite: Composite, plan: Plan) -> Self:
        """
        Flies one flock per seed under `vmap`, compiling once for the batch,
        with each launch and each Brownian path deriving from `plan.seed`,
        and under a plan setting a turn, each flock again in the same batch
        with the initiating flank left unturned. The flight runs in chunks
        of `plan.framed(CHUNK_S)` frames, printing the frames flown after
        each.
        """
        keys    = split(seeded(plan.seed), plan.seeds)
        turning = array([True, False]) if plan.turn_deg else array([True])
        # Neither `opened` nor `kept` reads these, so reset them in the static plan.
        fixed = plan.model_copy(
            update = {
                name: Plan.model_fields[name].default
                for name in (
                    "airspeeds_m_s", "seed", "settled_s",
                    "shape_every_s", "turning_deg_s", "turning_window_s"
                )
            }
        )
        state = launched_batch(
            composite = composite,
            keys      = keys,
            plan      = fixed,
            turning   = turning
        )
        chunks = []
        first  = 0
        while first < plan.frames:
            count         = min(plan.framed(CHUNK_S) or 1, plan.frames - first)
            state, frames = flown_batch(
                air       = air,
                composite = composite,
                count     = count,
                first     = jnp.asarray(first),
                keys      = keys,
                plan      = fixed,
                state     = state,
                turning   = turning
            )
            chunks.append(tree.map(asarray, frames))
            first += count
            print(f"{first}/{plan.frames} frames flown", flush=True)
        lanes = tree.map(lambda *parts: concatenate(parts, axis=2), *chunks)
        onset = state[-1]
        return cls(
            composite = composite,
            frames    = tree.map(lambda leaf: leaf[0], lanes),
            plan      = plan,
            unturned = tree.map(lambda leaf: leaf[1], lanes) if plan.turn_deg else None,
            turn     = tree.map(
                lambda leaf: asarray(leaf[0]),
                onset
            ) if plan.turn_deg and int(onset.step[0, 0]) >= 0 else None
        )

    def largest(self, frame: int, seed: int) -> Flock:
        """
        Keeps the largest group one seed's frame splits into.
        """
        labels = grouped(asarray(self.frames.positions)[seed, frame], self.reach_m)
        return tree.map(
            lambda frames: frames[seed, frame, labels == bincount(labels).argmax()],
            self.frames
        )

    def likelihoods(self, air: Air, composites: dict[str, Composite]) -> Dataset:
        """
        Ranks `composites` by how well each one's drift explains the frames'
        one-step increments, each frame one integrator step apart, through
        a Gaussian likelihood per step fitted to each composite's residuals
        in the plane across each velocity, the form heading likelihoods
        take, and through the coefficient of each drift in a least-squares
        regression of the increments on all of them.

        Returns:
            By composite, `log_likelihood`, per drone and per step, and
            `coefficient`.
        """
        commands = asarray(self.frames.commands)
        rates    = asarray(
            across(diff(commands, axis=1) / self.plan.frame_s, commands[:, :-1])
        )
        drifts = {name: asarray(
            self.drifts(air, item)
        ) for name, item in composites.items()}
        variances = [((rates - drift) ** 2).sum(
            -1
        ).mean() / 2 for drift in drifts.values()]
        library = stack([drift.ravel() for drift in drifts.values()], axis=1)
        return Dataset(
            {
                "coefficient": (
                    "model",
                    linalg.lstsq(library, rates.ravel(), rcond=None)[0]
                ),

                "log_likelihood": (
                    "model",
                    [-(log(2 * pi * value) + 1) for value in variances]
                )
            },
            coords = {"model": list(drifts)}
        )

    def progress(
        self,
        index : int,
        seed  : int,
        step  : str,
        total : int
    ):
        """
        Reports completed batches and any remainder in a long measurement.
        """
        if total > RANK_BATCH and (index % RANK_BATCH == 0 or index == total):
            print(
                f"seed {seed + 1}/{self.plan.seeds}, {index}/{total} frames {step}",
                flush = True
            )

    def ranked_frames(
        self,
        groups : list[tuple[ndarray, ndarray]],
        modes  : tuple[bool, ...],
        seed   : int
    ) -> Iterator[tuple[ndarray, ndarray, ndarray]]:
        """
        Yields the rank readings of each group from one seed, reporting
        completed frames on long flights after their matrices are pooled.
        """
        # Keep negative seeds in a separate spawn key from unsigned entropy words.
        start = self.plan.seed
        draws = default_rng(
            [start, seed] if start >= 0 else SeedSequence(-start, spawn_key=(1, seed))
        )
        total = len(groups)
        for index, (cloud, motion) in enumerate(groups, start=1):
            yield ranked_frame(
                cloud   = cloud,
                count   = self.plan.neighbors,
                draws   = draws,
                modes   = modes,
                motion  = motion,
                reach_m = self.reach_m
            )
            self.progress(index, seed, "ranked", total)

    def recording(self, drones: int = 48, every_s: float = 1.0) -> Dataset:
        """
        Records the first seed's flight for a drawing of it.

        Args:
            drones: The most drones to keep a path of, evenly spaced by
                    index.
            every_s: The time between the kept positions, in seconds.

        Returns:
            The position and state of each kept drone once every `every_s`,
            and at every kept frame the alarmed and firing counts, the radius
            of gyration, and the mean east position over every drone.
        """
        positions = asarray(self.frames.positions[0])
        states    = asarray(self.frames.alarms[0])[..., 0].astype(int)
        offsets   = positions - positions.mean(1, keepdims=True)
        every     = max(self.plan.framed(every_s), 1)
        frames    = slice(every - 1, None, every)
        flock     = positions.shape[1]
        shown     = arange(0, flock, max(flock // drones, 1))[:drones]
        return Dataset(
            {
                "alarmed"     : ("time_s", (states == Alarm.ALARMED).sum(-1)),
                "center_x_m"  : ("time_s", positions[..., 0].mean(-1)),
                "firing"      : ("time_s", (states == Alarm.FIRING).sum(-1)),
                "radius_m"    : ("time_s", sqrt((offsets**2).sum(-1).mean(-1))),
                "track_m"     : (
                    ("track_s", "drone", "axis"),
                    positions[frames][:, shown]
                ),
                "track_state" : (("track_s", "drone"), states[frames][:, shown])
            },
            coords = {
                "time_s"  : self.plan.times,
                "track_s" : self.plan.times[frames]
            }
        )

    def settled_groups(self) -> Iterator[list[tuple[ndarray, ndarray]]]:
        """
        Reads, for each seed, the positions and the mean velocity of the
        largest group of each frame `Plan.shape_frames` picks, skipping
        a frame whose largest group holds no more drones than a drone has
        neighbors.
        """
        plan       = self.plan
        positions  = asarray(self.frames.positions)
        velocities = asarray(self.frames.velocities)
        for seed in range(plan.seeds):
            found = []
            for frame in plan.shape_frames:
                cloud  = positions[seed, frame]
                labels = grouped(cloud, self.reach_m)
                inside = labels == bincount(labels).argmax()
                if inside.sum() > plan.neighbors:
                    found.append(
                        (cloud[inside], velocities[seed, frame][inside].mean(0))
                    )

            yield found

    def turns(self) -> Iterator[tuple[ndarray, ndarray, ndarray, ndarray]]:
        """
        Reads each seed's initiators and positions at onset, heading
        rotation from the last frame ending at or before that step, and
        velocities from the next frame on.
        """
        turned, unturned = (
            asarray(flock.headings)[..., :2] @ array([1, 1j])
            for flock in (self.frames, self.unturned)
        )
        for seed, step in enumerate(self.turn.step):
            start = int(step) // self.plan.frame_every
            yield (
                self.turn.initiators[seed],
                self.turn.positions[seed],
                turned[seed, start-1:] / unturned[seed, start-1:],
                asarray(self.frames.velocities)[seed, start:]
            )


def alpha_shape(cloud: ndarray, reach_m: float) -> tuple[ndarray, ndarray, float]:
    """
    Builds the α-shape of `cloud` at `reach_m` from the tetrahedra
    `alpha_simplices` keeps.

    Returns:
        Whether each drone sits on a triangle exactly one kept tetrahedron
        holds, the shape's border, whether each sits inside the shape, a
        corner of a kept tetrahedron off the border, so a drone no kept
        tetrahedron reaches counts as neither, and the shape's volume, in
        cubic meters.
    """
    cells, faces, volumes = alpha_simplices(cloud, reach_m)
    border                = isin(arange(len(cloud)), faces)
    return border, isin(arange(len(cloud)), cells) & ~border, float(volumes.sum())


def alpha_simplices(
    cloud   : ndarray,
    reach_m : float
) -> tuple[ndarray, ndarray, ndarray]:
    """
    Triangulates `cloud` and marks the tetrahedra of the α-shape at
    `reach_m`, those whose circumscribed sphere is narrower than `reach_m`,
    a flat tetrahedron, which the triangulation lays across points sharing
    one sphere and whose volume falls within the precision of `cloud` of the
    product of its edges, taking the circle through its first three corners
    in place of a sphere, unbounded where those corners share a line.

    Returns:
        Each retained tetrahedron and each exposed face by corner index,
        and each retained tetrahedron's volume, in cubic meters.
    """
    cloud = asarray(cloud)
    try:
        triangulation = Delaunay(cloud)
    except QhullError:
        if linalg.matrix_rank(cloud - cloud[0]) == 3:
            raise
        return zeros((0, 4), int), zeros((0, 3), int), zeros(0)

    simplices = triangulation.simplices
    corners   = cloud[simplices]
    edges     = corners[:, 1:] - corners[:, :1]
    volumes   = abs(linalg.det(edges)) / 6
    solid     = 6 * volumes > finfo(cloud.dtype).resolution * (
        linalg.norm(edges, axis=-1)
              .prod(-1)
    )
    squared = (corners[solid] ** 2).sum(-1)
    centers = linalg.solve(
        2 * edges[solid],
        (squared[:, 1:] - squared[:, :1])[..., newaxis]
    )[..., 0]
    flat          = edges[~solid]
    across        = 2 * linalg.norm(linalg.cross(flat[:, 0], flat[:, 1]), axis=-1)
    radii         = full(len(simplices), inf)
    radii[solid]  = linalg.norm(centers - corners[solid, 0], axis=-1)
    radii[~solid] = divide(
        linalg.norm([flat[:, 0], flat[:, 1], flat[:, 1] - flat[:, 0]], axis=-1).prod(0),
        across,
        out   = full(len(flat), inf),
        where = across > 0
    )
    held          = radii < reach_m
    adjacent      = triangulation.neighbors[held]
    cells         = simplices[held]
    row, opposite = ((adjacent < 0) | ~held[adjacent]).nonzero()
    faces         = cells[row][arange(4) != opposite[:, newaxis]].reshape(-1, 3)
    return cells, faces, volumes[held]


def clearance(points: ndarray, triangles: ndarray) -> ndarray:
    """
    Reads the distance from each point to its triangle, perpendicular over
    the face and to the nearest segment elsewhere.
    """
    edges   = triangles[:, [1, 2, 0]] - triangles
    offsets = points[:, newaxis] - triangles
    normal  = linalg.cross(edges[:, 0], edges[:, 1])
    normal /= maximum(linalg.norm(normal, axis=-1, keepdims=True), finfo(float).tiny)
    over    = (einsum("ijk,ik->ij", linalg.cross(edges, offsets), normal) >= 0).all(1)
    lengths = einsum("ijk,ijk->ij", edges, edges)
    along   = clip(einsum("ijk,ijk->ij", edges, offsets) / lengths, 0, 1)
    nearest_edge = linalg.norm(offsets - along[..., newaxis] * edges, axis=-1).min(1)
    return np_where(over, abs(einsum("ij,ij->i", offsets[:, 0], normal)), nearest_edge)


def correlated(
    cloud  : ndarray,
    shares : ndarray,
    speeds : ndarray
) -> tuple[ndarray, float, float]:
    """
    Reads the correlation of one frame's speed fluctuations by distance,
    each drone's speed less the flock's mean, summed over the pairs in each
    bin through a weighted `KDTree.count_neighbors` and divided by the pairs
    the bin holds and by the fluctuations' variance.

    Args:
        cloud: The drones' positions, in meters.
        shares: The edges of the bins, as shares of the flock's extent.
        speeds: The drones' speeds through the air, in meters per second.

    Returns:
        The correlation in each bin, `nan` for a bin holding no pair, the
        extent, the largest distance between two drones, and the distance
        where the correlation first falls to zero, interpolated between the
        two bins about it and `nan` where it stays positive, both in meters.
    """
    try:
        boundary = cloud[ConvexHull(cloud).vertices]
    except QhullError:
        boundary = cloud
    extent = float(pdist(boundary).max(initial=0.0))
    tree   = KDTree(cloud)
    swings = speeds - speeds.mean()
    edges  = shares * extent
    summed = tree.count_neighbors(
        tree,
        edges,
        cumulative = False,
        weights    = (swings, swings)
    )
    pairs = tree.count_neighbors(tree, edges, cumulative=False)
    curve = divide(
        summed[1:],
        pairs[1:] * (swings**2).mean(),
        out   = full(len(edges) - 1, nan),
        where = (pairs[1:] > 0) & (swings.var() > 0)
    )
    held    = isfinite(curve)
    centers = ((edges[1:] + edges[:-1]) / 2)[held]
    found   = curve[held]
    index   = first_zero(found)
    zero    = (
        nan if index == found.size
        else centers[0] if index == 0
        else interp(0.0, found[[index, index - 1]], centers[[index, index - 1]])
    )
    return curve, extent, float(zero)


def crossed(
    clouds     : ndarray,
    frame_s    : float,
    reach_m    : float,
    velocities : ndarray,
    window     : int
) -> float:
    """
    Fits the speed at which one flock's fastest turn crosses it, from the
    radial acceleration of each drone over the turn, the frames where the
    rotation of the flock's mean heading over `window` frames stays above
    half its peak, widened by `window` frames on each side, or the peak's
    frame alone where the peak falls on the first or the last.

    Each pair's delay is the lag maximizing the normalized cross-correlation
    of their radial accelerations, read for one drone against every other at
    once from the product of their spectra, zero-padded to twice the frames
    so no lag wraps around. A drone ranks by how many drones it leads less
    how many lead it, its turning time is the mean, over each drone ranked
    ahead, of that drone's time plus the pair's delay, and the distance
    the turn has crossed by then is the cube root of the drones turned over
    the flock's density inside its α-shape at `reach_m`, fitted against the
    times of the first half of the ranks of the drones the shape reaches.

    Args:
        clouds: The drones' positions at each frame, in meters, `(n_frames,
                n_drones, 3)`.
        frame_s: The time between two frames, in seconds.
        reach_m: The scale of the α-shape the density is read inside.
        velocities: The drones' velocities through the air at each frame, in
                    meters per second.
        window: The frames the rotation of the mean heading is read over.

    Returns:
        The speed of the turn, in meters per second, `nan` where the shape
        reaches no drone or every drone it reaches turns at the same time.
    """
    headings = asarray(unit(velocities.mean(1)))
    rotation = arccos(
        clip(einsum("ti,ti->t", headings[:-window], headings[window:]), -1, 1)
    )
    peak       = int(argmax(rotation))
    start, end = (
        peak_widths(rotation, [peak])[2:] if 0 < peak < rotation.size - 1
        else ([peak], [peak])
    )
    turning = velocities[max(int(start[0]) - window, 0) : int(end[0]) + 2 * window]
    pushed  = gradient(turning, frame_s, axis=0)
    along   = einsum("tni,tni->tn", pushed, asarray(unit(turning)))
    radial  = sqrt(clip((pushed**2).sum(-1) - along**2, 0, None)).T
    radial  = radial / clip(
        linalg.norm(radial, axis=1, keepdims=True),
        finfo(float).tiny,
        None
    )
    padded  = 2 * radial.shape[1]
    spectra = fft.rfft(radial, padded, axis=1)
    lags    = fft.fftfreq(padded, 1 / padded) * frame_s
    delays  = stack(
        [
            lags[argmax(fft.irfft(spectra * own.conj(), padded, axis=1), axis=1)]
            for own in spectra
        ]
    )
    order = argsort(-sign(delays).sum(1), kind="stable")
    times = zeros(len(order))
    for rank, drone in enumerate(order[1:], start=1):
        ahead        = order[:rank]
        times[drone] = (times[ahead] + delays[ahead, drone]).mean()

    border, inside, volume = alpha_shape(clouds[peak + window // 2], reach_m)
    held   = border | inside
    turned = sort(times[held])[: held.sum() // 2]
    if volume == 0 or turned.std() == 0:
        return nan

    reached = (arange(1, turned.size + 1) * volume / held.sum()) ** (1 / 3)
    return float(linregress(turned, reached).slope)


def directions(cloud: ndarray, count: int) -> tuple[ndarray, ndarray]:
    """
    Reads each drone's `count` nearest neighbors once, returning the unit
    vectors toward them and their distances in meters.
    """
    points  = asarray(cloud, dtype=float)
    offsets = take_along_axis(
        points[..., newaxis, :],
        nearest(count, points)[..., newaxis],
        axis = -3
    ) - points[..., newaxis, :]
    lengths = linalg.norm(offsets, axis=-1)
    return offsets / maximum(lengths[..., newaxis], finfo(float).tiny), lengths


def first_zero(curve: ndarray) -> int:
    """
    Finds the index of the first value at or below zero, or the length of a
    curve holding none.
    """
    crossed = flatnonzero(curve <= 0)
    return crossed[0] if crossed.size else curve.size


@filter_jit
def extremes(air: Air, positions: Array, times: Array) -> tuple[Array, Array]:
    """
    Reduces the readings of each frame before visiting the next so only two
    values per frame and seed survive the interpolation.
    """
    def sampled(frame: tuple[Array, Array]) -> tuple[Array, Array]:
        """
        Reads the extremes of one frame at its own time.
        """
        read = vmap(air.sampled, in_axes=(0, None))(*frame)
        return read["temperature"].max(-1), read["front"].min(-1)

    hottest, closest = lax.map(sampled, (positions.swapaxes(0, 1), times))
    return hottest.max(0), closest.min(0)


@filter_jit
def warmth(air: Air, positions: Array, times: Array) -> Array:
    """
    Averages the excess over the ambient profile the drones of each seed
    read, over every drone and frame, one frame at a time.
    """
    def sampled(frame: tuple[Array, Array]) -> Array:
        """
        Reads the mean excess of one frame at its own time.
        """
        return vmap(air.sampled, in_axes=(0, None))(*frame)["excess"].mean(-1)

    return lax.map(sampled, (positions.swapaxes(0, 1), times)).mean(0)


def flank_initiators(headings: Array, plan: Plan, positions: Array) -> Array:
    """
    Selects the boolean mask of the `plan.turn_initiators` drones on the
    outer flank that banks inward through `plan.turn_deg`, relative to the
    flock's mean heading.
    """
    side   = 1.0 if plan.turn_deg >= 0 else -1.0
    flank  = side * unit(cross(jnp.array([0.0, 0.0, 1.0]), unit(headings.mean(0))))
    picked = jnp.argsort(positions @ flank)[:plan.turn_initiators]
    return jnp.zeros(len(positions), dtype=bool).at[picked].set(True)


@filter_jit
def flown_batch(
    air       : Air,
    composite : Composite,
    count     : int,
    first     : Array,
    keys      : Array,
    plan      : Plan,
    state     : State,
    turning   : Array
) -> tuple[State, Flock]:
    """
    Flies one chunk across seeds and turn controls. All share the same step,
    so the turn selection stays under a scalar conditional.
    """
    seeds = vmap(
        lambda key, turn, held: kept(
            air       = air,
            composite = composite,
            count     = count,
            first     = first,
            key       = key,
            plan      = plan,
            state     = held,
            turning   = turn
        ),
        in_axes = (0, None, 0)
    )
    return vmap(seeds, in_axes=(None, 0, 0))(keys, turning, state)


def grouped(cloud: ndarray, hop_m: float) -> ndarray:
    """
    Labels the group each drone of `cloud` flies in, two drones sharing a
    group where a chain of hops under `hop_m` joins them.
    """
    return connected_components(
        (tree := KDTree(cloud)).sparse_distance_matrix(tree, hop_m),
        directed = False
    )[1]


def integrated(curve: ndarray, step: float) -> float:
    """
    Reads the integrated time of a normalized autocorrelation `curve`
    sampled every `step` as emcee's `integrated_time` does, one plus twice
    the sum over the first lags, up to the first lag at least five times
    that time, past which the noise dominates the sum. `auto_window` reads
    the first lag where no lag closes the window, so such a curve sums to
    its last lag.
    """
    times = 2 * cumsum(curve) - 1
    return times[auto_window(times, 5) or -1] * step


def kept(
    air       : Air,
    composite : Composite,
    count     : int,
    first     : Array | int,
    key       : Array,
    plan      : Plan,
    state     : State,
    turning   : Array | bool = True
) -> tuple[State, Flock]:
    """
    Flies one flock from `state` through `count` frames from frame `first`,
    an outer `lax.scan` keeping every `frame_every`-th step of an inner
    one, each inner step hearing over the radio, moving the flock through
    `stepped`, and then banking the initiating flank inward where `turning`
    holds.

    Args:
        air: The channels each drone reads.
        composite: The slots the flock flies under.
        count: The frames to fly.
        first: The frame the flight resumes at.
        key: The key the launch, the Brownian path, each lost packet, and
             each step of the noise slot's state derive from.
        plan: The plan the flock flies to.
        state: The flock, what each drone heard, the broadcasts, the
               initiating flank mask, and the reference heading at frame
               `first`, as `opened` returns them at frame 0.
        turning: Whether the initiating flank turns, which leaves every draw
                 as it is either way.

    Returns:
        The state after the last frame, and the flock at each frame flown.
    """
    _, path_key, radio_key, noise_key = split(key, 4)
    path = VirtualBrownianTree(
        0.0,
        plan.duration_s + plan.step_s,
        key   = path_key,
        shape = state[0].increments,
        tol   = plan.resolution_s
    )
    radio     = composite.radio
    lag       = round(composite.lag_s / plan.step_s)
    turn_step = round(plan.turn_at_s / plan.step_s)
    ramp_s    = plan.turn_ramp_s * plan.similarity
    turn_rad  = plan.turn_rad
    omega_z   = turn_rad / ramp_s if ramp_s > 0 else 0.0

    def advance(state: State, step: Array) -> tuple[State, None]:
        """
        Advances the flock, what each drone heard, the broadcasts the radio
        keeps, and the turn state by one step.
        """
        flock, inbox, sent, turn = state
        heard, sent              = radio.heard(
            flock,
            inbox,
            radio_key,
            lag,
            sent,
            step,
            plan.step_s
        )
        moved = stepped(
            air       = air,
            composite = composite,
            flock     = flock,
            inbox     = heard,
            key       = fold_in(noise_key, step),
            path      = path,
            plan      = plan,
            t         = step * plan.step_s
        )
        if plan.turn_deg:
            turn = lax.cond(
                step == turn_step,
                lambda: Turn(
                    initiators = flank_initiators(
                        headings  = flock.headings,
                        plan      = plan,
                        positions = flock.positions
                    ),
                    positions = flock.positions,
                    reference = unit(flock.headings.mean(0)),
                    step      = step
                ),
                lambda: turn
            )
            reference = turn.reference
            elapsed   = (step - turn_step + 1) * plan.step_s
            progress  = (
                jnp.clip(elapsed / ramp_s, 0.0, 1.0)
                if ramp_s > 0 else where(step >= turn_step, 1.0, 0.0)
            )
            yaw     = progress * turn_rad
            ca, sa  = jnp.cos(yaw), jnp.sin(yaw)
            desired = plan.cruise_m_s * unit(
                jnp.array(
                    [
                        ca * reference[0] - sa * reference[1],
                        sa * reference[0] + ca * reference[1],
                        reference[2]
                    ]
                )
            )
            active  = (step >= turn_step) & turning & turn.initiators
            ramping = active & (elapsed <= ramp_s) if ramp_s > 0 else jnp.zeros_like(
                active
            )
            turned = tree_at(
                lambda held: (held.commands, held.spins),
                moved,
                (
                    where(active[:, None], desired, moved.commands),
                    where(
                        ramping[:, None],
                        jnp.array([0.0, 0.0, omega_z]),
                        where(active[:, None], jnp.zeros(3), moved.spins)
                    )
                )
            )
        else:
            turned = moved
        return (turned, heard, sent, turn), None

    def frame(state: State, start: Array, /) -> tuple[State, Flock]:
        """
        Advances the flock through `frame_every` steps, keeping the last.
        """
        ahead = lax.scan(advance, state, start + lax.iota("int32", plan.frame_every))[0]
        return ahead, ahead[0]

    return lax.scan(
        frame,
        state,
        plan.frame_every * (first + lax.iota("int32", count))
    )


@filter_jit
def launched_batch(
    composite : Composite,
    keys      : Array,
    plan      : Plan,
    turning   : Array
) -> State:
    """
    Launches each seed once and shares its initial state across turn
    controls.
    """
    return tree.map(
        lambda leaf: jnp.broadcast_to(leaf, (len(turning), *leaf.shape)),
        vmap(lambda key: opened(composite, key, plan))(keys)
    )


def mean_sky_visibility(
    cloud         : ndarray,
    opacity_scale : float = Projection().opacity_scale,
    radius_m      : float = Projection().radius_m
) -> float:
    """
    Computes the mean unoccluded sky fraction over the 64-direction
    Fibonacci sphere across every drone in `cloud`, evaluating Beer-Lambert
    radiative-transfer optical depth from every other drone at silhouette
    radius `radius_m` and peak optical depth `opacity_scale`.
    """
    if len(cloud) == 0:
        return 1.0

    visible = 0.0
    for start in range(0, len(cloud), CLOUD_BLOCK):
        observers = cloud[start:start + CLOUD_BLOCK]
        depth     = zeros((len(observers), len(SKY_RAYS)))
        for first in range(0, len(cloud), CLOUD_BLOCK):
            offsets   = cloud[first:first + CLOUD_BLOCK] - observers[:, newaxis]
            distances = linalg.norm(offsets, axis=-1)
            others    = distances > 0
            bearings  = divide(
                offsets,
                distances[..., newaxis],
                out   = zeros(offsets.shape),
                where = others[..., newaxis]
            )
            dots   = einsum("ijd,md->ijm", bearings, SKY_RAYS)
            hyp    = hypot(distances, radius_m)
            cap    = clip(radius_m**2 / (hyp * (hyp + distances)), 1e-12, None)
            depth += np_where(
                others[..., newaxis],
                exp(-clip(1.0 - dots, 0.0, None) / cap[..., newaxis]),
                0.0
            ).sum(axis=1)
        visible += exp(-opacity_scale * depth).sum()
    return float(visible / (len(cloud) * len(SKY_RAYS)))


def moving(motion: ndarray) -> ndarray:
    """
    Lays out the axes moving with a flock as rows, the unit `motion`, the
    horizontal axis across it, and the one completing a right-handed frame,
    taking the east axis as the reference where the motion is near vertical.
    """
    reference = array([0.0, 0.0, 1.0] if abs(motion[2]) < 0.99 else [1.0, 0.0, 0.0])
    sideways  = np_cross(reference, motion)
    sideways /= linalg.norm(sideways)
    return stack([motion, sideways, np_cross(motion, sideways)])


def nearer(distances: ndarray, points: ndarray, surface: ndarray) -> ndarray:
    """
    Marks the neighbors strictly nearer than the α-shape border. A triangle
    can come within the farthest neighbor only if its center is within that
    distance plus the triangle's radius. Check those faces alone.
    """
    centers      = surface.mean(1)
    radii        = linalg.norm(surface - centers[:, newaxis], axis=-1).max(1)
    tree         = KDTree(centers)
    closest_face = tree.query(points)[1]
    boundary     = clearance(points, surface[closest_face])
    active       = flatnonzero(distances[:, 0] < boundary)
    upper        = minimum(boundary, distances[:, -1])
    batch        = max(1, FACE_PAIRS // len(surface))
    for start in range(0, len(active), batch):
        group      = active[start:start + batch]
        candidates = tree.query_ball_point(
            points[group],
            upper[group] + radii.max(),
            return_sorted = False
        )
        rows = repeat(group, [len(found) for found in candidates])
        if not rows.size:
            continue

        faces = concatenate(candidates).astype(int)
        close = (faces != closest_face[rows]) & (
            linalg.norm(
                points[rows] - centers[faces],
                axis = -1
            ) <= upper[rows] + radii[faces]
        )
        rows = rows[close]
        if rows.size:
            minimum.at(boundary, rows, clearance(points[rows], surface[faces[close]]))

    return distances < boundary[:, newaxis]


def opened(composite: Composite, key: Array, plan: Plan) -> State:
    """
    Launches one flock and opens what each drone heard, the broadcasts
    the radio keeps, and the empty turn state, from the key `kept` flies
    it under.
    """
    launch = plan.launched(split(key, 4)[0])
    return (
        launch,
        *composite.radio.opened(
            launch,
            round(composite.lag_s / plan.step_s),
            plan.step_s
        ),
        Turn(
            initiators = jnp.zeros(plan.drones, dtype=bool),
            positions  = launch.positions,
            reference  = jnp.array([1.0, 0.0, 0.0], dtype=launch.velocities.dtype),
            step       = jnp.int32(-1)
        )
    )


def pair_counts(bins: ndarray, cloud: ndarray) -> ndarray:
    """
    Counts unordered pairs in shells starting at zero. KDTree compares
    squared distances, so bracket each boundary with consecutive floats.
    Where any pair falls between those squares, bin the rounded distances in
    blocks, counting each pair once within or across blocks.
    """
    edges     = bins[1:].astype(float)
    edges[-1] = nextafter(edges[-1], inf)
    bounds    = stack([nextafter(edges, -inf), edges], axis=1).ravel()
    tree      = KDTree(cloud)
    counts    = tree.count_neighbors(tree, bounds, cumulative=False)
    if counts[1::2].any():
        pairs = zeros(len(edges), dtype=int)
        for start in range(0, len(cloud), CLOUD_BLOCK):
            block  = cloud[start:start + CLOUD_BLOCK]
            pairs += histogram(pdist(block), bins)[0]
            if start:
                pairs += histogram(cdist(block, cloud[:start]), bins)[0]
        return pairs

    counts[0] -= len(cloud)
    return counts[::2] // 2


def pooled(
    samples : Iterable[tuple[ndarray, ndarray, ndarray]],
    shape   : tuple[int, ...]
) -> tuple[ndarray, ndarray]:
    """
    Pools the neighbor direction matrices in axes moving with each frame.
    The first diagonal entry is the mean squared cosine with the motion.

    Args:
        samples: Each frame's directions, counted ranks and mean velocity.
        shape: The shape of the counts, one per mode and rank.

    Returns:
        The squared projection of the motion on the eigenvector of the
        smallest eigenvalue, and the mean squared cosine, with `nan` at
        any rank no frame counts.
    """
    counts = zeros(shape, int)
    matrix = zeros((*shape, 3, 3))
    for vectors, mask, motion in samples:
        speed = linalg.norm(motion)
        if not speed:
            continue
        turned  = einsum("...ird,ed->...ire", vectors, moving(asarray(motion) / speed))
        counts += mask.sum(-2)
        matrix += einsum("...ir,...ire,...irf->...ref", mask, turned, turned)

    matrix    /= maximum(counts, 1)[..., newaxis, newaxis]
    cosine     = matrix[..., 0, 0]
    anisotropy = linalg.eigh(matrix)[1][..., 0, 0] ** 2
    anisotropy[counts == 0] = cosine[counts == 0] = nan
    return anisotropy, cosine


def propagated(
    clouds  : ndarray,
    firing  : ndarray,
    frame_s : float
) -> tuple[float, float]:
    """
    Fits the speed and squared correlation of first firing distance with
    time, measuring each drone at the first firing frame from its nearest
    initiator. Stop at the end of the first pulse. With fewer than three
    distinct arrival times the fit cannot distinguish a steady front from
    two points, so both values are missing.
    """
    edges = flatnonzero(diff(firing.any(-1).astype(int), append=0, prepend=0))
    if not len(edges):
        return nan, nan

    pulse   = firing[edges[0]:edges[1]]
    reached = pulse.any(0)
    first   = pulse[:, reached].argmax(0)
    if len(unique(first)) < 3:
        return nan, nan

    start = clouds[edges[0], reached]
    fit   = linregress(first * frame_s, KDTree(start[first == 0]).query(start)[0])
    return float(fit.slope), float(fit.rvalue**2)


def ranked_frame(
    cloud   : ndarray,
    count   : int,
    draws   : Generator,
    modes   : tuple[bool, ...],
    motion  : ndarray,
    reach_m : float
) -> tuple[ndarray, ndarray, ndarray]:
    """
    Reads each rank's directions and border mask on the group and its
    uniform null, triangulating the group once for both. Points outside
    every kept tetrahedron and those on the border contribute no ranks.
    """
    cells, faces, volumes = alpha_simplices(cloud, reach_m)
    shape                 = (len(modes), len(cloud), count)
    mask = zeros(shape, bool)
    if not volumes.sum():
        return zeros((*shape, 3)), mask, motion

    samples = stack(
        [
            uniform_in_shape(
                cells   = cells,
                cloud   = cloud,
                draws   = draws,
                volumes = volumes
            ) if uniform else cloud
            for uniform in modes
        ]
    )
    frames, distances = directions(samples, count)
    inside            = ones(shape[:-1], bool)
    if False in modes:
        inside[modes.index(False)] = isin(arange(len(cloud)), cells) & ~isin(
            arange(len(cloud)),
            faces
        )

    if inside.any():
        mask[inside] = nearer(
            distances = distances[inside],
            points    = asarray(samples[inside], dtype=float),
            surface   = asarray(cloud, dtype=float)[faces]
        )

    return frames, mask, motion


def ratio_on_border(cloud: ndarray, reach_m: float, spacings: ndarray) -> float:
    """
    Divides the mean density of the drones on the border of the α-shape of
    `cloud` at `reach_m` by that of the drones inside it, each from the cube
    of its distance in `spacings` to its nearest neighbor, `nan` where no
    drone sits inside it.
    """
    border, inside, _ = alpha_shape(cloud, reach_m)
    density           = spacings**-3.0
    return (
        density[border].mean() / density[inside].mean()
        if inside.any() else nan
    )


@filter_jit
def replayed(
    *,
    air       : Air,
    composite : Composite,
    cruise    : float,
    current   : Flock,
    earlier   : Flock,
    neighbors : int,
    sent      : Flock,
    times     : ndarray
) -> Array:
    """
    Replays a batch of seeds and frames through one compiled drift.
    """
    def drift(earlier: Flock, flock: Flock, sent: Flock, t: Array) -> Array:
        """
        Computes the drift across each command of one flock at `t`.
        """
        sensed = Observation.sensed(
            air    = air,
            count  = neighbors,
            cruise = cruise,
            flock  = flock,
            inbox  = Inbox.from_broadcast(earlier, composite.radio, sent),
            t      = t
        )
        return across(vmap(composite)(sensed)[0], flock.commands)

    return vmap(vmap(drift), in_axes=(0, 0, 0, None))(earlier, current, sent, times)


def response(
    distances  : ndarray,
    plan       : Plan,
    rotation   : ndarray,
    initiators : ndarray | None = None
) -> tuple[float, float]:
    """
    Fits how one flock's shells of drones respond to a turn.

    Args:
        distances: Each drone's distance from the initiating flank's
                   centroid as the turn began, in meters.
        plan: The plan the flock flew to.
        rotation: The rotation of each drone's heading away from its heading
                  in the unturned flight, from the frame before the turn
                  began, as a complex number on the unit circle, `(n_frames,
                  n_drones)`.
        initiators: Boolean mask of the initiating drones to leave out of
                    the shells, or `None` to leave out the single nearest
                    drone.

    Returns:
        The speed of the response, in meters per second, zero where fewer than
        three shells respond at distinct times, and the farthest shell's
        peak rotation over the turn.
    """
    if initiators is None:
        order = argsort(distances)[1:]
    else:
        followers = flatnonzero(~initiators)
        order     = followers[argsort(distances[followers])]
    if not order.size:
        return 0.0, nan

    shells = array_split(order, min(5, order.size))
    curves = abs(
        angle(
            uniform_filter1d(
                stack([rotation[:, shell].mean(1) for shell in shells]),
                plan.window // 5 + 1,
                axis = 1
            )
        )
    )
    turn   = abs(plan.turn_rad)
    joined = curves >= turn / 2
    joins  = joined.any(1)
    times  = plan.frame_s * argmax(joined[joins], axis=1)
    reach  = float(curves[-1].max() / turn)
    if joins.sum() < 3 or times.std() == 0:
        return 0.0, reach

    spans = asarray([distances[shell].mean() for shell in shells])[joins]
    return max(float(linregress(times, spans).slope), 0.0), reach


def stepped(
    air       : Air,
    composite : Composite,
    flock     : Flock,
    inbox     : Inbox,
    key       : Array,
    path      : AbstractPath | Callable[[Array, Array], tuple[Array, Array]],
    plan      : Plan,
    t         : Array
) -> Flock:
    """
    Moves one flock through one step of the composite, sensing once from
    what each drone heard, advancing through one `Euler().step` over the
    drift and the Brownian increments `path` gives between `t` and `t +
    plan.step_s`, then applying the discrete updates:

    - The turn of each command at the change in spin the step reaches
    - The speed, the cruise speed where the speed slot holds it and
      otherwise the stepped command's part along the drone's last command
    - The plant's bounds on each command and a lower bound of zero on
      height above the ground
    - The step of the states the noise and escape slots hold on each drone

    Args:
        air: The channels each drone reads.
        composite: The slots the flock flies under.
        flock: The flock at `t`.
        inbox: What each drone heard of every other by `t`.
        key: The key the noise slot's draws at this step derive from.
        path: The Brownian path the increments are read from, or a function
              of the step's two ends returning them.
        plan: The plan the flock flies to.
        t: The time, in seconds since the flight started.

    Returns:
        The flock at `t + plan.step_s`.
    """
    sensed = Observation.sensed(
        air    = air,
        count  = plan.neighbors,
        cruise = plan.cruise_m_s,
        flock  = flock,
        inbox  = inbox,
        t      = t
    )
    terms = MultiTerm(ODETerm(composite.drift), ControlTerm(composite.diffusion, path))
    moved, *_ = EULER.step(terms, t, t + plan.step_s, flock, sensed, None, False)
    turned    = tree_at(
        lambda held: held.commands,
        moved,
        moved.commands
        + plan.step_s * cross(moved.spins - flock.spins, flock.commands)
    ).cruising(
        plan.cruise_m_s if composite.speed.fixed
        else (moved.commands * unit(flock.commands)).sum(-1, keepdims=True)
    )
    held = tree_at(
        lambda kept_flock: (kept_flock.commands, kept_flock.positions),
        turned,
        (composite.plant.held(turned.commands), turned.positions.at[:, 2].max(0.0))
    )
    return composite.excited(held, key, sensed, plan.step_s)


def turning_radius_cv(
    initiators : ndarray,
    plan       : Plan,
    rotation   : ndarray,
    velocities : ndarray
) -> float:
    """
    Computes the coefficient of variation of per-drone turning radii `v_i
    / omega_i` across non-initiating drones that rotate through at least a
    quarter of the turn, `nan` where fewer than three drones turn past the
    rate floor.

    Args:
        initiators: Boolean mask of the initiating flank drones.
        plan: The plan the flock flew to.
        rotation: Differential complex heading rotation from the frame
                  before the turn began, `(n_post, n_drones)`.
        velocities: Post-turn air velocities, `(n_post - 1, n_drones, 3)`,
                    in meters per second.

    Returns:
        The coefficient of variation of turning radii across turning
        followers, or `nan` where too few drones turn.
    """
    dtheta = abs(angle(rotation))
    if dtheta.shape[0] < 3:
        return nan

    followers = (dtheta.max(axis=0) >= 0.25 * abs(plan.turn_rad)) & ~initiators
    if followers.sum() < 3:
        return nan

    rates  = percentile(diff(dtheta[:, followers], axis=0) / plan.frame_s, 90, axis=0)
    speeds = linalg.norm(velocities[:, followers, :2], axis=-1).mean(axis=0)
    valid  = rates > 0.05 / plan.similarity
    if valid.sum() < 3:
        return nan

    radii = speeds[valid] / rates[valid]
    return float(radii.std() / max(radii.mean(), finfo(float).tiny))


def uniform_in_shape(
    cells   : ndarray,
    cloud   : ndarray,
    draws   : Generator,
    volumes : ndarray
) -> ndarray:
    """
    Draws one point per drone inside the group's α-shape. Each tetrahedron
    draws in proportion to its volume, each point uniformly by barycentric
    weights. An empty shape leaves the cloud in place with no counted ranks.
    """
    if not volumes.sum():
        return cloud

    weights = asarray(volumes, dtype=float)
    drawn   = draws.choice(len(cells), size=len(cloud), p=weights / weights.sum())
    return einsum(
        "ij,ijk->ik",
        draws.dirichlet(ones(4), size=len(cloud)),
        asarray(cloud)[cells[drawn]]
    )
