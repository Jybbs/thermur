"""
Holds `Flight`, a `lax.scan` over diffrax's `Euler().step` flying one
flock per seed, beside each statistic its frames give, which the `flight`,
`frames`, and `statistics` steps and `thermur fly` read.
"""

from collections.abc import Callable
from diffrax         import AbstractPath, ControlTerm, Euler, MultiTerm, ODETerm, VirtualBrownianTree
from equinox         import Module, field, tree_at
from jax             import Array, jit, lax, tree, vmap
from jax.numpy       import cross, where
from jax.random      import fold_in, key as seeded, split
from numpy         import (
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
    concat,
    cross as np_cross,
    diff,
    einsum,
    empty,
    exp,
    fft,
    flatnonzero,
    full,
    histogram,
    isin,
    linalg,
    linspace,
    log,
    maximum,
    nan,
    ndarray,
    newaxis,
    ones,
    pi,
    stack,
    take_along_axis,
    trapezoid
)
from numpy.random           import Generator, default_rng
from scipy.ndimage          import uniform_filter1d
from scipy.signal           import find_peaks
from scipy.sparse.csgraph   import connected_components
from scipy.spatial          import ConvexHull, KDTree
from scipy.spatial.distance import pdist
from scipy.stats            import linregress
from typing                 import Self
from xarray                 import Dataset

from thermur.controller.schemas import Composite, Flock, Inbox, Observation, across, nearest, unit
from thermur.environment.air    import Air
from thermur.metrics.schemas    import Plan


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

    unturned: Flock | None = None
    """
    The flock at each kept frame flown from the same launch, Brownian path,
    and radio draws with the first drone left unturned, or `None` under a
    plan setting no turn.
    """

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
        Integrates the autocorrelation of each drone's heading relative to
        the flock's, up to its first zero, in seconds.
        """
        headings = asarray(self.settled.headings)
        relative = headings - headings.mean(2, keepdims=True)
        frames   = relative.shape[1]
        spectrum = fft.rfft(relative, 2 * frames, axis=1)
        lagged   = fft.irfft(abs(spectrum) ** 2, axis=1)[:, :frames].sum(-1).mean(-1)
        return asarray(
            [
                trapezoid(curve[: first_zero(curve)], dx=self.plan.frame_s)
                for curve in lagged / (frames - arange(frames)) / lagged[:, :1] * frames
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
        Divides the density of the drones on the flock's convex hull by that
        of the rest, each from the cube of its nearest-neighbor distance,
        which holds a border drone's reading free of the empty space beyond
        the hull, over the last frames.
        """
        return asarray(
            [
                [
                    ratio_on_hull(cloud, spacing)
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
    def fragments(self) -> ndarray:
        """
        Counts the groups the last frame splits into.
        """
        return asarray([labels.max() + 1 for labels in self.groups], dtype=float)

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
    def groups(self) -> list[ndarray]:
        """
        Labels the group each drone of the last frame flies in, one row
        per seed.
        """
        return [self.grouped(cloud) for cloud in asarray(self.frames.positions)[:, -1]]

    @property
    def last(self) -> Flock:
        """
        Keeps the last ten frames, which the neighbor statistics read.
        """
        return tree.map(lambda array: array[:, -10:], self.frames)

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
            pairs = stack([pdist(cloud) for cloud in frames]).ravel()
            shape = histogram(pairs, self.bins)[0] / centers**2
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
    def settled(self) -> Flock:
        """
        Leaves out the frames before `settled_s`.
        """
        first = self.plan.framed(self.plan.settled_s)
        return tree.map(lambda array: array[:, first:], self.frames)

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
    def statistics(self) -> Dataset:
        """
        Lays out every statistic the frames give as the table a recorded
        run saves, by seed, each distance bin at its center in multiples of
        the launch's `spacing_m`, so flights launched at different spacings
        share their bins.
        """
        groups = self.settled_groups()
        return Dataset(
            {
                "alignment_by_distance" : (
                    ("seed", "distance"),
                    self.alignment_by_distance
                ),
                "alignment_by_rank"     : (("seed", "rank"), self.alignment_by_rank),
                **{
                    name: (("seed", "rank"), value)
                    for name, value in zip(
                        (
                            "neighbor_anisotropy", "neighbor_cosine_sq",
                            "uniform_anisotropy", "uniform_cosine_sq"
                        ),
                        (
                            *self.anisotropy(groups=groups),
                            *self.anisotropy(groups=groups, uniform=True)
                        ),
                        strict = True
                    )
                },
                **{
                    name: ("seed", getattr(self, name))
                    for name in (
                        "aspect_ratio", "autocorrelation_s", "border_density",
                        "fragments", "polarization", "spacing_m",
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
        Reads how the first drone's turn reaches the flock, averaging
        the rotation of each drone's heading away from its heading in the
        unturned flight over shells of equal count at growing distance from
        the first drone, which leaves out each drone's own noise and every
        rotation the turn did not cause.

        Returns:
            The speed of the response across the flock, from a line through
            each shell's distance against the first frame it has rotated
            through half the turn, in meters per second, and the farthest
            shell's rotation at the flight's end over the turn. Both are `nan`
            for a plan with no turn.
        """
        plan = self.plan
        if not plan.turn_deg:
            return (nan * ones(plan.seeds),) * 2

        start            = plan.framed(plan.turn_at_s)
        turned, unturned = (
            asarray(flock.headings)[:, start - 1 :, :, :2] @ array([1, 1j])
            for flock in (self.frames, self.unturned)
        )
        return tuple(
            asarray(
                [
                    response(
                        plan      = plan,
                        distances = linalg.norm(cloud - cloud[0], axis=-1),
                        rotation  = rotation
                    )
                    for rotation, cloud in zip(
                        turned / unturned,
                        asarray(self.frames.positions)[:, start - 1],
                        strict = True
                    )
                ]
            ).T
        )

    def anisotropy(
        self,
        groups  : list[list[tuple[ndarray, ndarray]]] | None = None,
        uniform : bool = False
    ) -> tuple[ndarray, ndarray]:
        """
        Reads how each rank's neighbors sit about the flock's motion over
        the largest group of each settled frame, counting a neighbor only
        where it sits nearer the drone than the group's convex hull and
        pooling the matrix of neighbor directions, in the frame moving with
        the flock, over the frames of a seed, as the starling study defines
        it, and skipping a frame whose largest group holds no more drones
        than a drone has neighbors.

        Args:
            groups:  The groups `settled_groups` reads, which a caller
                     reading both a group and its uniform null passes in to
                     group each frame once.
            uniform: Whether to read points drawn uniformly inside the
                     convex hull of each group in its place.

        Returns:
            The squared projection of the group's mean velocity on the
            eigenvector of the pooled matrix's smallest eigenvalue, and the
            mean squared cosine between a neighbor's direction and that
            velocity, each `(n_seeds, n_neighbors)`, `nan` for a seed with
            no frame to read and for a rank no neighbor counts at.
        """
        plan  = self.plan
        reads = []
        for seed, found in enumerate(groups or self.settled_groups()):
            draws  = default_rng([plan.seed, seed])
            clouds = [
                uniform_in_hull(cloud, draws) if uniform else cloud
                for cloud, _ in found
            ]
            reads.append(
                pooled(
                    frames  = [directions(cloud, plan.neighbors) for cloud in clouds],
                    masks   = [nearer(cloud, plan.neighbors) for cloud in clouds],
                    motions = asarray(unit(asarray([motion for _, motion in found])))
                )
                if clouds else (full(plan.neighbors, nan),) * 2
            )

        return tuple(stack(part) for part in zip(*reads, strict=True))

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

        def drift(earlier: Flock, flock: Flock, sent: Flock, t: Array) -> Array:
            """
            Computes the drift across each command of one flock at `t`.
            """
            sensed = Observation.sensed(
                air    = air,
                count  = self.plan.neighbors,
                cruise = self.plan.cruise_m_s,
                flock  = flock,
                inbox  = Inbox.from_broadcast(earlier, composite.radio, sent),
                t      = t
            )
            return across(vmap(composite)(sensed)[0], flock.commands)

        def taken(indices: ndarray) -> Flock:
            """
            Reads the frames at `indices`, the first frame standing for any
            before it.
            """
            return tree.map(
                lambda leaf: asarray(leaf)[:, clip(indices, 0, None)],
                self.frames
            )

        return jit(vmap(vmap(drift), in_axes=(0, 0, 0, None)))(
            taken(late - self.plan.framed(composite.lag_s)),
            taken(arange(times.size)),
            taken(late),
            times
        )

    @classmethod
    def flown(cls, air: Air, composite: Composite, plan: Plan) -> Self:
        """
        Flies one flock per seed under `vmap`, compiling once for the batch,
        with each launch and each Brownian path deriving from `plan.seed`,
        and under a plan setting a turn, each flock again in the same batch
        with the first drone left unturned.
        """
        lanes = tree.map(
            asarray,
            jit(
                vmap(
                    vmap(
                        lambda key, turning: kept(
                            air       = air,
                            composite = composite,
                            key       = key,
                            plan      = plan,
                            turning   = turning
                        ),
                        in_axes = (0, None)
                    ),
                    in_axes = (None, 0)
                )
            )(
                split(seeded(plan.seed), plan.seeds),
                array([True, False]) if plan.turn_deg else array([True])
            )
        )
        return cls(
            composite = composite,
            frames    = tree.map(lambda leaf: leaf[0], lanes),
            plan      = plan,
            unturned  = tree.map(lambda leaf: leaf[1], lanes) if plan.turn_deg else None
        )

    def grouped(self, cloud: ndarray) -> ndarray:
        """
        Labels the group each drone of `cloud` flies in, two drones sharing
        a group where a chain of hops under three times `spacing_m` joins
        them.
        """
        return connected_components(
            (tree := KDTree(cloud)).sparse_distance_matrix(
                tree,
                3 * self.plan.spacing_m
            ),
            directed = False
        )[1]

    def largest(self, frame: int, seed: int) -> Flock:
        """
        Keeps the largest group one seed's frame splits into.
        """
        labels = self.grouped(asarray(self.frames.positions)[seed, frame])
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
                "coefficient"    : (
                    "model",
                    linalg.lstsq(library, rates.ravel(), rcond=None)[0]
                ),
                "log_likelihood" : (
                    "model",
                    [-(log(2 * pi * value) + 1) for value in variances]
                )
            },
            coords = {"model": list(drifts)}
        )

    def settled_groups(self) -> list[list[tuple[ndarray, ndarray]]]:
        """
        Reads, for each seed, the positions and the mean velocity of the
        largest group of each settled frame, skipping a frame whose largest
        group holds no more drones than a drone has neighbors.
        """
        plan       = self.plan
        positions  = asarray(self.frames.positions)
        velocities = asarray(self.frames.velocities)
        groups     = []
        for seed in range(plan.seeds):
            found = []
            for frame in range(plan.framed(plan.settled_s), plan.frames):
                cloud  = positions[seed, frame]
                labels = self.grouped(cloud)
                inside = labels == bincount(labels).argmax()
                if inside.sum() > plan.neighbors:
                    found.append(
                        (cloud[inside], velocities[seed, frame][inside].mean(0))
                    )

            groups.append(found)

        return groups


def directions(cloud: ndarray, count: int) -> ndarray:
    """
    Points a unit vector from each drone of `cloud` to each of its `count`
    nearest neighbors, `(n_drones, count, 3)`.
    """
    return asarray(unit(cloud[nearest(count, cloud)] - cloud[:, newaxis]))


def first_zero(curve: ndarray) -> int:
    """
    Finds the index of the first value at or below zero, or the length of a
    curve holding none.
    """
    crossed = flatnonzero(curve <= 0)
    return crossed[0] if crossed.size else curve.size


def kept(
    air       : Air,
    composite : Composite,
    key       : Array,
    plan      : Plan,
    turning   : Array | bool = True
) -> Flock:
    """
    Flies one flock, an outer `lax.scan` keeping every `frame_every`-th
    step of an inner one, each inner step hearing over the radio, moving the
    flock through `stepped`, and then setting the first drone's turn where
    `turning` holds.

    Args:
        air: The channels each drone reads.
        composite: The slots the flock flies under.
        key: The key the launch, the Brownian path, each lost packet, and
             each step of the noise slot's state derive from.
        plan: The plan the flock flies to.
        turning: Whether the first drone turns, which leaves every draw as
                 it is either way.

    Returns:
        The flock at each kept frame.
    """
    launch_key, path_key, radio_key, noise_key = split(key, 4)
    launch = plan.launched(launch_key)
    path   = VirtualBrownianTree(
        0.0,
        plan.duration_s + plan.step_s,
        key   = path_key,
        shape = launch.shapes,
        tol   = plan.resolution_s
    )
    radio = composite.radio
    lag   = round(composite.lag_s / plan.step_s)

    def advance(
        state : tuple[Flock, Inbox, Flock],
        step  : Array
    ) -> tuple[tuple[Flock, Inbox, Flock], None]:
        """
        Advances the flock, what each drone heard, and the broadcasts the
        radio keeps by one step.
        """
        flock, inbox, sent = state
        t           = step * plan.step_s
        heard, sent = radio.heard(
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
            t         = t
        )
        turned = tree_at(
            lambda held: held.commands,
            moved,
            moved.commands.at[0].set(
                where((t >= plan.turn_at_s) & turning, plan.turned, moved.commands[0])
            )
        ) if plan.turn_deg else moved
        return (turned, heard, sent), None

    def frame(
        state : tuple[Flock, Inbox, Flock],
        start : Array,
        /
    ) -> tuple[tuple[Flock, Inbox, Flock], Flock]:
        """
        Advances the flock through `frame_every` steps, keeping the last.
        """
        ahead = lax.scan(advance, state, start + lax.iota("int32", plan.frame_every))[0]
        return ahead, ahead[0]

    return lax.scan(
        frame,
        (launch, *radio.opened(launch, lag, plan.step_s)),
        plan.frame_every * lax.iota("int32", plan.frames)
    )[1]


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


def nearer(cloud: ndarray, count: int) -> ndarray:
    """
    Marks which of each drone's `count` nearest neighbors sit nearer to it
    than the convex hull of `cloud` does, `(n_drones, count)`.
    """
    facets = ConvexHull(cloud).equations
    return (
        linalg.norm(cloud[nearest(count, cloud)] - cloud[:, newaxis], axis=-1)
        < -(cloud @ facets[:, :3].T + facets[:, 3]).max(1)[:, newaxis]
    )


def pooled(
    frames  : list[ndarray],
    masks   : list[ndarray],
    motions : ndarray
) -> tuple[ndarray, ndarray]:
    """
    Reads the neighbors' anisotropy from the matrix of their directions
    pooled over frames, `<u u^T>` at each rank, whose eigenvalues lie within
    a few percent of each other, so one frame's eigenvector is near random,
    each frame's directions taken in the axes moving with its motion.

    Args:
        frames: Each frame's neighbor directions, `(n_drones, n_neighbors,
                3)`.
        masks: Whether each frame's neighbor counts, `(n_drones,
               n_neighbors)`.
        motions: The unit vector along each frame's motion, `(n_frames, 3)`.

    Returns:
        The squared projection of the motion on the eigenvector of the
        pooled matrix's smallest eigenvalue, and the mean squared cosine
        between a neighbor's direction and the motion, each `(n_neighbors,)`,
        `nan` at a rank no frame counts a neighbor at.
    """
    moved = [
        einsum("ird,ed->ire", found, moving(motion))
        for found, motion in zip(frames, motions, strict=True)
    ]
    counts = sum(mask.sum(0) for mask in masks)
    safe   = maximum(counts, 1)
    matrix = sum(
        einsum("ir,ire,irf->ref", mask, turned, turned)
        for mask, turned in zip(masks, moved, strict=True)
    ) / safe[:, newaxis, newaxis]
    cosine = sum(
        (mask * turned[..., 0] ** 2).sum(0)
        for mask, turned in zip(masks, moved, strict=True)
    ) / safe
    unread     = counts == 0
    anisotropy = linalg.eigh(matrix)[1][:, 0, 0] ** 2
    anisotropy[unread] = cosine[unread] = nan
    return anisotropy, cosine


def ratio_on_hull(cloud: ndarray, spacings: ndarray) -> float:
    """
    Divides the mean density of the drones on the convex hull of `cloud` by
    that of the rest, each from the cube of its distance in `spacings` to
    its nearest neighbor.
    """
    border  = isin(arange(len(cloud)), ConvexHull(cloud).vertices)
    density = spacings**-3.0
    return density[border].mean() / density[~border].mean()


def response(
    distances : ndarray,
    plan      : Plan,
    rotation  : ndarray
) -> tuple[float, float]:
    """
    Fits how one flock's shells of drones respond to a turn.

    Args:
        distances: Each drone's distance from the first drone as the turn
                   began, in meters.
        plan: The plan the flock flew to.
        rotation: The rotation of each drone's heading away from its heading
                  in the unturned flight, from the frame before the turn
                  began, as a complex number on the unit circle, `(n_frames,
                  n_drones)`.

    Returns:
        The speed of the response, in meters per second, zero where fewer than
        three shells respond at distinct times, and the farthest shell's
        rotation at the flight's end over the turn.
    """
    shells = array_split(argsort(distances)[1:], 5)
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
    reach  = float(curves[-1, -plan.window :].mean() / turn)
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
    path      : AbstractPath | Callable[[Array, Array], Flock],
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
    - The plant's bounds on each command
    - The step of the noise slot's state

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
    moved, *_ = Euler().step(terms, t, t + plan.step_s, flock, sensed, None, False)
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
        lambda kept_flock: kept_flock.commands,
        turned,
        composite.plant.held(turned.commands)
    )
    return composite.excited(held, key, sensed, plan.step_s)


def uniform_in_hull(cloud: ndarray, draws: Generator) -> ndarray:
    """
    Draws as many points as `cloud` holds, uniformly inside its convex
    hull, keeping the points of a box about the cloud that every facet's
    half-space holds.
    """
    facets = ConvexHull(cloud).equations
    drawn  = empty((0, 3))
    while len(drawn) < len(cloud):
        box   = draws.uniform(cloud.min(0), cloud.max(0), cloud.shape)
        drawn = concat([drawn, box[(box @ facets[:, :3].T + facets[:, 3] <= 0).all(1)]])

    return drawn[: len(cloud)]
