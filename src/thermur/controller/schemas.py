"""
Holds the records of the numerical core, meaning the `Alarm` states of the
escape slot, the `Flock` a flight steps, the `Radio` carrying each drone's
state to the others and the `Inbox` it keeps, the `Observation` that is
the one input a slot reads, the abstract `Component` filling a slot with
the `Escape`, `Heading`, `Noise`, `Speed`, and `Thermal` bases, and the
`Composite` summing the slots the settings nest by name.
"""

from dataclasses import fields
from enum        import IntEnum
from equinox     import Module, field, filter_jit, tree_at
from functools   import partial
from itertools   import product
from jax         import Array, ShapeDtypeStruct, lax, pure_callback, tree, vmap
from jax.numpy import (
    broadcast_to,
    concatenate,
    cross,
    einsum,
    exp,
    finfo,
    full,
    hypot,
    isfinite,
    linalg,
    maximum,
    ones_like,
    sqrt,
    stack,
    unique,
    vectorize,
    where,
    zeros_like
)
from jax.random import fold_in, uniform
from lineax     import FunctionLinearOperator
from math       import inf
from numpy         import (
    arange,
    argsort,
    array,
    asarray,
    concatenate as np_concatenate,
    cos,
    cumsum,
    fill_diagonal,
    floor,
    lexsort,
    ndarray,
    newaxis,
    pi,
    ravel_multi_index,
    repeat,
    searchsorted,
    sin,
    stack as np_stack,
    take_along_axis,
    zeros
)
from numpy.linalg  import norm
from pydantic      import Field
from scipy.spatial import KDTree
from typing        import Annotated, ClassVar, Self

from thermur.environment.air     import Air
from thermur.environment.plant   import Plant
from thermur.environment.schemas import Count, NonNegative, Positive, documented
from thermur.pipeline.settings   import Settings


class Alarm(IntEnum):
    """
    The state a drone holds in the escape slot's excitable medium, compared
    against the first column of `Flock.alarms` inside `jit`.
    """

    ALARMED = 1
    """
    Flying with the flock, its alertness at or above the alarm.
    """

    FIRING = 2
    """
    Firing, the state its neighbors copy.
    """

    REFRACTORY = 3
    """
    Flying with the flock after firing, starting no firing.
    """

    RESTING = 0
    """
    Flying with the flock, its alertness below the alarm.
    """


class Flock(Module):
    """
    The state of every drone. The shape of `strains` is `(..., n_drones)`,
    that of `alarms` is `(..., n_drones, 4)`, and all other arrays have
    shape `(..., n_drones, 3)`. The leading axes can hold a flight's frames
    or a batch of seeds.
    """

    alarms: Array
    """
    The state the escape slot holds on each drone, all zero under a slot
    holding none, in four columns:

    - Its `Alarm`
    - Its alertness
    - The seconds left in its state, which under an alarm at rest or
      building counts down to a copied firing
    - The side its zig pushes toward, one to the left of the heading and
      minus one to the right
    """

    commands: Array
    """
    The velocity each drone's controller commands, in meters per second,
    which its own velocity follows through the plant.
    """

    forces: Array
    """
    The state the noise slot holds on each drone, in the units that slot
    names, zero under a slot holding none.
    """

    positions: Array
    """
    Each drone's east, north, and height above the ground, in meters.
    """

    spins: Array
    """
    Each drone's spin, the angular velocity at which its command turns, in
    radians per second, zero under a heading slot holding none.
    """

    strains: Array
    """
    Each drone's heat strain, the rise of its body temperature the heat it
    has stored makes, in kelvin, `(..., n_drones)`.
    """

    velocities: Array
    """
    Each drone's velocity through the air, in meters per second.
    """

    @property
    def aspect_ratios(self) -> Array:
        """
        Reads the flock's shape from the eigenvalues of `gyration`, in
        ascending order, as the length of each axis over the thinnest's.
        """
        lengths = sqrt(linalg.eigvalsh(self.gyration))
        return lengths / lengths[..., :1]

    @property
    def gyration(self) -> Array:
        """
        Computes the gyration tensor, the mean outer product of each drone's
        offset from the flock's center, `(..., 3, 3)`, in square meters.
        """
        offsets = self.positions - self.positions.mean(-2, keepdims=True)
        return einsum("...ni,...nj->...ij", offsets, offsets) / offsets.shape[-2]

    @property
    def headings(self) -> Array:
        """
        Divides each drone's velocity by its speed.
        """
        return unit(self.velocities)

    @property
    def increments(self) -> tuple[ShapeDtypeStruct, ShapeDtypeStruct]:
        """
        Lays out the two Brownian increments in seed order, the command
        first and the force second. A new state such as the alarm must leave
        those draws unchanged.
        """
        return tree.map(
            lambda leaf: ShapeDtypeStruct(leaf.shape, leaf.dtype),
            (self.commands, self.forces)
        )

    @property
    def polarization(self) -> Array:
        """
        Computes the length of the mean heading, from zero for headings that
        cancel to one for a flock flying as one.
        """
        return linalg.norm(self.headings.mean(-2), axis=-1)

    def cruising(self, speed_m_s: float | Array) -> Self:
        """
        Scales each drone's command to `speed_m_s`, one speed for every
        drone or one per drone as `(..., n_drones, 1)`, keeping its
        direction.
        """
        return tree_at(
            lambda flock: flock.commands,
            self,
            speed_m_s * unit(self.commands)
        )


class Inbox(Module):
    """
    The state of each sender a drone holds in its table as the drone last
    heard it over the radio, each array laid out as `(n_receivers, n_slots,
    ...)`, a slot holding no sender naming the receiver itself.
    """

    alarms: Array
    """
    Each held sender's escape state in the broadcast the receiver last heard.
    """

    delayed: Array
    """
    Each held sender's velocity `Composite.lag_s` before the broadcast the
    receiver last heard, in meters per second.
    """

    forces: Array
    """
    Each held sender's noise state in the broadcast the receiver last heard.
    """

    heard: Array
    """
    Whether each slot holds a broadcast of its sender younger than the
    radio's hold.
    """

    lists: Array
    """
    The senders each drone's table held at each of the last steps the radio
    keeps, `(n_kept, n_drones, n_slots)`, the neighbor list each broadcast
    carries, the step `s` under the index `s % n_kept`.
    """

    positions: Array
    """
    Each held sender's position in the broadcast the receiver last heard, in
    meters.
    """

    received: Array
    """
    The step at which the receiver last took a packet from each held sender.
    """

    senders: Array
    """
    The drone each slot holds.
    """

    spins: Array
    """
    Each held sender's spin in the broadcast the receiver last heard, in
    radians per second.
    """

    velocities: Array
    """
    Each held sender's velocity in the broadcast the receiver last heard, in
    meters per second.
    """

    @classmethod
    def from_broadcast(
        cls,
        earlier : Flock,
        radio   : Radio,
        sent    : Flock
    ) -> Self:
        """
        Builds the inbox in which every drone last heard the broadcast
        `sent` from the `radio.slots` nearest other drones within
        `radio.range_m` of it as `sent` went out, each sender's velocity
        `Composite.lag_s` before it read from `earlier`, and each packet
        taken at step zero.

        The search bins the drones into a grid of cells `radio.range_m` wide
        on the host, each drone measuring only the drones in its own cell
        and the cells beside it, ties going to the lower index.
        """
        drones         = sent.positions.shape[-2]
        indices, heard = pure_callback(
            partial(gridded, range_m=radio.range_m, slots=radio.slots),
            (
                ShapeDtypeStruct((drones, radio.slots), "int32"),
                ShapeDtypeStruct((drones, radio.slots), "bool")
            ),
            sent.positions,
            vmap_method = "expand_dims"
        )
        senders = where(heard, indices, arange(drones)[:, newaxis])
        return cls(
            alarms     = sent.alarms[senders],
            delayed    = earlier.velocities[senders],
            forces     = sent.forces[senders],
            heard      = heard,
            lists      = senders[newaxis],
            positions  = sent.positions[senders],
            received   = zeros_like(senders),
            senders    = senders,
            spins      = sent.spins[senders],
            velocities = sent.velocities[senders]
        )


@documented
class Radio(Module):
    """
    The link each drone broadcasts its position, its velocity, its spin,
    its noise state, its escape state, and its table's senders over, each
    packet reaching another drone within range late, at a fixed rate,
    and only where the link does not lose it, after the simulated radios
    of an outdoor drone flock, each receiver forgetting a sender once
    `hold_periods` packet periods pass with no packet from it, the neighbor
    hold time of the mobile ad hoc routing protocols.

    Each receiver keeps in its table the `slots` nearest senders it hears,
    and learns a sender beyond its table in two ways:

    - The sender appears in the neighbor list a member of its table
      broadcasts, as OLSR populates its 2-hop neighbor set in section 8.2
      of RFC 3626
    - The sender is another drone in the `slots` places along the Z-order
      curve of the broadcasts that start `slots / 2` before its own, which
      reaches a drone whose members list no sender in range
    """

    delay_s: NonNegative = field(default=1.0, static=True)
    """
    The age of a broadcast as it arrives, in seconds.
    """

    hold_periods: Count = field(default=3, static=True)
    """
    The number of packet periods after its last packet for which a receiver
    keeps hearing a sender, by default the three refresh intervals the
    mobile ad hoc routing protocols OLSR and NHDP set as the neighbor hold
    time.
    """

    loss: Annotated[float, Field(ge=0, lt=1)] = 0.4
    """
    The share of the packets between two drones the link loses, each loss
    drawn apart from every other.
    """

    range_m: Positive = field(default=50.0, static=True)
    """
    The distance between two drones, as a packet is sent, past which the
    packet never arrives, in meters, by default the distance past which the
    outdoor drone flock's radios began to fail.
    """

    rate_hz: Positive = field(default=5.0, static=True)
    """
    The number of packets each drone sends each second.
    """

    slots: Count = field(default=16, static=True)
    """
    The number of senders each drone's table holds, at least the plan's
    `neighbors`, by default the smallest of 8, 12, 16, and 24 at which the
    seven nearest senders a table yields matched an exact search over the
    same broadcasts for more than 99.5% of the neighbors, measured at 1,000
    and 3,000 drones whose velocities scatter by 1.5 m/s, after 12 s under
    the default link, where it matched 99.70% and 99.65% of them.
    """

    def delay_steps(self, step_s: float) -> int:
        """
        Counts the steps of `step_s` that `delay_s` spans.
        """
        return round(self.delay_s / step_s)

    def delivered(
        self,
        broadcast : Flock,
        earlier   : Flock,
        flock     : Flock,
        inbox     : Inbox,
        key       : Array,
        listed    : Array,
        step      : Array,
        step_s    : float
    ) -> Inbox:
        """
        Delivers the packet falling at `step` to each receiver from three
        kinds of sender:

        - Each sender its table holds
        - Each sender the neighbor lists of the members it hears name
        - Each other drone in the `slots` places along the Z-order curve
          that start `slots / 2` before its own

        A packet arrives where its sender broadcast from within `range_m`
        of the receiver and the link keeps it. Each receiver then keeps in
        its table the `slots` nearest of these senders and of those it still
        holds, ranked by the positions it heard.

        Args:
            broadcast: The broadcast each drone sent `delay_s` earlier.
            earlier: The flock `Composite.lag_s` before `broadcast`.
            flock: The state each drone now holds.
            inbox: What each drone heard by the step before.
            key: The key each packet's loss derives from.
            listed: The senders each drone's table held as it sent
                    `broadcast`, `(n_drones, n_slots)`.
            step: The number of steps since launch.
            step_s: The step of the integrator, in seconds.

        Returns:
            What each drone heard by `step`.
        """
        drones, slots = inbox.senders.shape
        rows          = arange(drones)[:, newaxis]

        def arrived(senders: Array) -> Array:
            """
            Finds whether the packet from each of `senders` reaches its row,
            a drone never hearing itself.
            """
            sent_m = linalg.norm(
                broadcast.positions[senders] - broadcast.positions[:, newaxis],
                axis = -1
            )
            return (
                (sent_m <= self.range_m)
                & (self.draws(key, rows, senders, step) < 1 - self.loss)
                & (senders != rows)
            )

        curve = zorder(broadcast.positions)
        # Tied Z-order codes still give every drone one place on the curve.
        rank = curve.at[curve].set(
            lax.iota(curve.dtype, drones),
            unique_indices        = True,
            wrap_negative_indices = False
        )
        members = arrived(inbox.senders)
        found   = concatenate(
            [
                where(members[..., newaxis], listed[inbox.senders], rows[..., newaxis])
                .reshape(drones, -1),
                curve[(rank[:, newaxis] + arange(slots) - slots // 2).clip(
                    0,
                    drones - 1
                )]
            ],
            1
        )
        fresh = concatenate([members, arrived(found)], 1)
        alive = fresh.at[:, :slots].set(
            members
            | inbox.heard
            & (step - inbox.received < self.hold_periods * self.period_steps(step_s))
        )
        ids, first = vmap(
            partial(unique, fill_value=drones, return_index=True, size=alive.shape[1])
        )(where(alive, concatenate([inbox.senders, found], 1), drones))
        fresh   = fresh[rows, first]
        slot    = first.clip(0, slots - 1)
        heard_m = linalg.norm(
            where(
                fresh[..., newaxis],
                broadcast.positions[where(ids < drones, ids, rows)],
                inbox.positions[rows, slot]
            ) - flock.positions[:, newaxis],
            axis = -1
        )
        picked, kept = closest(slots, where(ids < drones, heard_m, inf))
        senders      = where(kept, ids[rows, picked], rows)
        taken        = fresh[rows, picked]
        held         = slot[rows, picked]

        def told(new: Array, old: Array) -> Array:
            """
            Reads each kept sender's state from the packet just taken, or
            from the slot it held where no packet came.
            """
            return where(taken[..., newaxis], new[senders], old[rows, held])

        return tree_at(
            lambda table: (
                table.alarms, table.delayed, table.forces, table.heard, table.positions,
                table.received, table.senders, table.spins, table.velocities
            ),
            inbox,
            (
                told(broadcast.alarms, inbox.alarms),
                told(earlier.velocities, inbox.delayed),
                told(broadcast.forces, inbox.forces),
                kept,
                told(broadcast.positions, inbox.positions),
                where(taken, step, inbox.received[rows, held]),
                senders,
                told(broadcast.spins, inbox.spins),
                told(broadcast.velocities, inbox.velocities)
            )
        )

    def draws(
        self,
        key       : Array,
        receivers : Array,
        senders   : Array,
        step      : Array
    ) -> Array:
        """
        Draws the uniform number each packet from `senders` to `receivers`
        at `step` compares with the loss, from a key folded from the step,
        the receiver, and the sender, so one pair at one step draws the same
        number wherever a search finds it.
        """
        stepped = fold_in(key, step)
        return vectorize(
            lambda receiver, sender: uniform(
                fold_in(fold_in(stepped, receiver), sender)
            )
        )(receivers, senders)

    @filter_jit
    def heard(
        self,
        flock  : Flock,
        inbox  : Inbox,
        key    : Array,
        lag    : int,
        sent   : Flock,
        step   : Array,
        step_s : float
    ) -> tuple[Inbox, Flock]:
        """
        Keeps the broadcast `flock` sends at `step` beside each drone's
        table as its neighbor list, then, where a packet falls at `step`,
        delivers the broadcasts sent `delay_s` earlier as `delivered` sets
        out, each drone holding what it last heard of a sender whose packet
        the link loses or whose distance kept it from arriving, and hearing
        that sender until `hold_periods` packet periods pass with no packet
        from it.

        Args:
            flock: The state each drone broadcasts.
            inbox: What each drone heard by the step before.
            key: The key each packet's loss derives from.
            lag: The number of steps `Composite.lag_s` spans.
            sent: The last `n_kept` broadcasts, with a leading axis on each
                  `Flock` array holding step `s` at `s % n_kept`.
            step: The number of steps since launch.
            step_s: The step of the integrator, in seconds.

        Returns:
            What each drone heard by `step`, and the broadcasts kept with
            `flock`'s among them.
        """
        kept = sent.positions.shape[0]
        sent = tree.map(
            lambda history, now: history.at[step % kept].set(now),
            sent,
            flock
        )
        listing = tree_at(
            lambda table: table.lists,
            inbox,
            inbox.lists.at[step % kept].set(inbox.senders)
        )
        late = step - self.delay_steps(step_s)
        return lax.cond(
            step % self.period_steps(step_s) == 0,
            lambda: self.delivered(
                broadcast = tree.map(lambda history: history[late % kept], sent),
                earlier = tree.map(lambda history: history[(late - lag) % kept], sent),
                flock   = flock,
                inbox   = listing,
                key     = key,
                listed  = listing.lists[late % kept],
                step    = step,
                step_s  = step_s
            ),
            lambda: listing
        ), sent

    def opened(self, flock: Flock, lag: int, step_s: float) -> tuple[Inbox, Flock]:
        """
        Builds what the radio holds at launch, every drone having heard the
        launch state of its `slots` nearest other drones within `range_m`
        of it, and every broadcast and neighbor list it keeps being the
        launch's, enough of them to deliver one `delay_s` late and its
        velocity `lag` steps before that.

        Returns:
            What each drone heard at launch, and the broadcasts kept.
        """
        kept  = self.delay_steps(step_s) + lag + 1
        inbox = Inbox.from_broadcast(flock, self, flock)
        return tree_at(
            lambda table: table.lists,
            inbox,
            broadcast_to(inbox.lists, (kept, *inbox.lists.shape[1:]))
        ), tree.map(lambda leaf: broadcast_to(leaf, (kept, *leaf.shape)), flock)

    def period_steps(self, step_s: float) -> int:
        """
        Counts the steps of `step_s` between two packets, at least one.
        """
        return max(round(1 / (self.rate_hz * step_s)), 1)

    def scaled(self, _: float) -> Self:
        """
        Leaves the radio as it stands, since its delay, its rate, its loss,
        its range, and its table are a drone radio's own at any spacing.
        """
        return self


class Observation(Module):
    """
    What each drone senses at one step, meaning its own state, the state
    of its topological neighbors as its radio last heard it, and the air at
    its position, each array laid out as `(n_drones, ...)` for a flock and
    without that axis once `vmap` hands one drone's view to a slot, so a
    slot holds no route to a drone its radio does not hear.
    """

    air: dict[str, Array]
    """
    Each channel of the air at the drone's position, by the channel's name.
    """

    alarm: Array
    """
    The escape state the drone holds.
    """

    alarms: Array
    """
    Each neighbor's escape state as its radio last heard it, `(n_neighbors,
    4)`, in the order of its rank.
    """

    centrality: Array
    """
    The length of the mean bearing of every sender the drone's radio holds,
    near zero inside the flock and rising toward one at its border.
    """

    cruise: Array
    """
    The speed the flight sets each drone to cruise at, in meters per second.
    """

    delayed: Array
    """
    Each neighbor's velocity `Composite.lag_s` before the state its radio last
    heard, `(n_neighbors, 3)`, in meters per second, in the order of its rank.
    """

    distances: Array
    """
    The distance to each neighbor, `(n_neighbors,)`, in meters, in the order
    of its rank.
    """

    filled: Array
    """
    Whether a sender fills each rank, `(n_neighbors,)`. A drone can reach
    a sender's reported position before the packet arrives.
    """

    force: Array
    """
    The state the noise slot holds on the drone.
    """

    forces: Array
    """
    Each neighbor's noise state as its radio last heard it, `(n_neighbors,
    3)`, in the order of its rank.
    """

    heard_distances: Array
    """
    The distance to each sender the drone's radio holds, `(n_slots,)`, in
    meters, zero for a slot holding no sender.
    """

    heard_offsets: Array
    """
    The offset of each sender the drone's radio holds from the drone,
    `(n_slots, 3)`, in meters, zero for a slot holding no sender.
    """

    neighbors: Array
    """
    Each neighbor's velocity as its radio last heard it, `(n_neighbors, 3)`,
    in meters per second, in the order of its rank.
    """

    offsets: Array
    """
    The offset of each neighbor from the drone, `(n_neighbors, 3)`, in meters,
    in the order of its rank.
    """

    position: Array
    """
    The drone's own east, north, and height above the ground, in meters.
    """

    spin: Array
    """
    The drone's own spin, the angular velocity at which its command turns,
    in radians per second.
    """

    spins: Array
    """
    Each neighbor's spin as its radio last heard it, `(n_neighbors, 3)`, in
    radians per second, in the order of its rank.
    """

    strain: Array
    """
    The drone's own heat strain, in kelvin of body temperature.
    """

    velocity: Array
    """
    The velocity the drone commands, in meters per second.
    """

    weights: Array
    """
    The rate at which the drone aligns with each neighbor, `(n_neighbors,)`,
    in reciprocal seconds, which `Composite` sets from its coupling slot.
    """

    @property
    def ahead(self) -> Array:
        """
        Computes the cosine of each neighbor's bearing off the drone's
        velocity, one for a neighbor straight ahead.
        """
        return self.bearings @ unit(self.velocity)

    @property
    def bearings(self) -> Array:
        """
        Divides each offset by its distance, a neighbor sitting on the drone
        taking a bearing of zero.
        """
        return self.offsets / maximum(
            self.distances,
            finfo(self.distances).tiny
        )[:, None]

    @property
    def heard_bearings(self) -> Array:
        """
        Divides each held sender's offset by its distance, an empty slot
        taking a bearing of zero.
        """
        return self.heard_offsets / maximum(
            self.heard_distances,
            finfo(self.heard_distances).tiny
        )[:, None]

    @property
    def wind(self) -> Array:
        """
        Gathers the east, north, and upward wind at the drone's position, in
        meters per second.
        """
        return stack([self.air[name] for name in ("u", "v", "w")], axis=-1)

    @classmethod
    def sensed(
        cls,
        air    : Air,
        count  : int,
        cruise : float,
        flock  : Flock,
        inbox  : Inbox,
        t      : Array
    ) -> Self:
        """
        Builds what every drone senses from its `count` nearest neighbors,
        ranked by the positions it heard among the senders `inbox` holds a
        broadcast of, the radio's range having acted on the true distance as
        each packet was sent.

        A rank no heard sender fills reads as a neighbor sitting on the
        drone and flying its command, so it adds nothing to a sum of offsets
        or of differences from the command, though it still counts toward a
        mean over the neighbors.

        Args:
            air: The channels each drone reads at its position.
            count: The number of neighbors each drone senses.
            cruise: The speed each drone cruises at, in meters per second.
            flock: The state each drone senses.
            inbox: The states each drone last heard of each sender its table
                   holds.
            t: The time, in seconds since the flight started.

        Returns:
            The observation of the flock, one row per drone.
        """
        positions       = flock.positions
        drones          = positions.shape[0]
        apart           = inbox.positions - positions[:, newaxis]
        indices, filled = closest(
            count     = count,
            distances = where(inbox.heard, linalg.norm(apart, axis=-1), inf)
        )
        rows  = arange(drones)[:, newaxis]
        found = filled[..., newaxis]
        slots = where(filled, indices, 0)

        def told(held: Array, own: Array) -> Array:
            """
            Reads what each drone heard of each neighbor in `held`, or `own`
            where no heard sender fills the rank.
            """
            return where(found, held[rows, slots], own[:, newaxis])

        offsets       = told(inbox.positions, positions) - positions[:, newaxis]
        heard_offsets = where(inbox.heard[..., newaxis], apart, 0.0)
        return cls(
            air        = air.sampled(positions, t),
            alarm      = flock.alarms,
            alarms     = told(inbox.alarms, flock.alarms),
            centrality = linalg.norm(
                where(inbox.heard[..., newaxis], unit(apart), 0.0).sum(1),
                axis = -1
            ) / maximum(inbox.heard.sum(1), 1),
            cruise          = full(drones, cruise),
            delayed         = told(inbox.delayed, flock.commands),
            distances       = linalg.norm(offsets, axis=-1),
            filled          = filled,
            force           = flock.forces,
            forces          = told(inbox.forces, flock.forces),
            heard_distances = linalg.norm(heard_offsets, axis=-1),
            heard_offsets   = heard_offsets,
            neighbors       = told(inbox.velocities, flock.commands),
            offsets         = offsets,
            position        = positions,
            spin            = flock.spins,
            spins           = told(inbox.spins, flock.spins),
            strain          = flock.strains,
            velocity        = flock.commands,
            weights         = zeros_like(indices, dtype="float32")
        )


class Component(Module):
    """
    One slot of the controller, whose fields are its parameters and whose
    call reads one drone's `Observation`, so it holds no route to any drone
    its radio does not hear.
    """

    lag_s: ClassVar[float] = 0.0
    """
    The age of the neighbor states the slot reads, in seconds.
    """

    def __call__(self, observation: Observation) -> Array:
        """
        Computes what the slot contributes for one drone, in the unit each
        slot's own base names.
        """
        raise NotImplementedError

    def scaled(self, factor: float) -> Self:
        """
        Carries the slot from a starling flock to one magnified by `factor`
        at the same speed, leaving a slot whose values are a drone flock's
        own as it stands.
        """
        return self

    def strained(self, observation: Observation, step_s: float) -> Array:
        """
        Computes the heat strain one drone holds after `step_s`, unchanged
        for a slot holding none.
        """
        return observation.strain


class Escape(Component):
    """
    The slot moving a drone through the `Alarm` states, whose call returns
    the acceleration it steers by, in meters per second squared.
    """

    def __call__(self, observation: Observation) -> Array:
        """
        Adds no acceleration for a slot steering by none.
        """
        return zeros_like(observation.velocity)

    def excited(
        self,
        delay_s     : float,
        draws       : Array,
        observation : Observation,
        step_s      : float
    ) -> Array:
        """
        Computes the escape state one drone holds after one step of
        `step_s`, leaving it as it stands for a slot whose state no step
        updates.

        Args:
            delay_s: The age of a radio broadcast as it arrives, in seconds.
            draws: Two numbers drawn uniformly between zero and one.
            observation: What the drone senses at the step's start.
            step_s: The step of the integrator, in seconds.
        """
        return observation.alarm


class Heading(Component):
    """
    The slot turning a drone toward its neighbors, whose call returns the
    pull of its neighbors in meters per second squared.
    """

    steering: ClassVar[bool] = True
    """
    Whether the pull only turns the drone's command, leaving its speed to
    the speed slot.
    """

    def kicked(self, increment: Array, observation: Observation) -> tuple[Array, Array]:
        """
        Passes a Brownian increment of the drone's command, across it, to
        the command whole, leaving the spin unchanged.

        Args:
            increment: The increment of the command across it, in meters
                       per second.
            observation: What the drone senses.

        Returns:
            The increment of the drone's command, in meters per second, and
            of its spin, in radians per second.
        """
        return increment, zeros_like(observation.spin)

    def steered(self, force: Array, observation: Observation) -> tuple[Array, Array]:
        """
        Adds `force` to the pull, keeping the part of the sum across the
        drone's command where the slot steers and otherwise the part of
        `force` alone, holding the spin at zero.

        Args:
            force: The other slots' acceleration on the drone, in meters per
                   second squared.
            observation: What the drone senses, its weights set.

        Returns:
            The rate of the drone's command, in meters per second squared,
            and of its spin, in radians per second squared.
        """
        pull    = self(observation)
        command = observation.velocity
        return (
            across(pull + force, command) if self.steering
            else pull + across(force, command),
            zeros_like(observation.spin)
        )


class Noise(Component):
    """
    The slot driving each drone with a Brownian increment, returning the
    acceleration its state adds, zero for a slot holding no state.
    """

    def __call__(self, observation: Observation) -> Array:
        """
        Adds no acceleration beside the increment `amplitudes` scales.
        """
        return zeros_like(observation.velocity)

    def amplitudes(self, observation: Observation) -> tuple[Array, Array]:
        """
        Computes what scales one drone's Brownian increments.

        Returns:
            The amplitude on the command, in meters per second per root
            second, and on the force, in meters per second squared per root
            second.
        """
        raise NotImplementedError

    def excited(
        self,
        delay_s     : float,
        draw        : Array,
        observation : Observation,
        step_s      : float,
        turn        : Array
    ) -> Array:
        """
        Computes the state one drone holds after one step of `step_s`,
        leaving it as it stands for a slot whose state no step updates.

        Args:
            delay_s: The age of a broadcast as it arrives, in seconds.
            draw: A number drawn uniformly between zero and one.
            observation: What the drone senses at the step's start, holding
                         the state the step leaves it.
            step_s: The step of the integrator, in seconds.
            turn: The roost's acceleration on the drone, in meters per
                  second squared.
        """
        return observation.force

    def relaxation(self, observation: Observation) -> Array:
        """
        Holds the force on one drone, in meters per second cubed.
        """
        return zeros_like(observation.force)


@documented
class Speed(Component):
    """
    The slot setting the rate of a drone's command along it, returning it in
    meters per second squared.
    """

    fixed: bool = field(default=False, static=True)
    """
    Whether a flight holds each drone at the cruise speed, leaving no speed
    to fluctuate.
    """

    def kicked(self, increment: Array, observation: Observation) -> Array:
        """
        Scales the part of a unit Brownian increment along the drone's
        command into the increment of its speed, in meters per second, none
        for a slot driving no noise of its own.
        """
        return zeros_like(increment)


class Thermal(Component):
    """
    The slot answering the air's excess over the ambient profile at a
    drone's own position, whose call returns an acceleration along the
    drone's command, in meters per second squared, and whose `aligning`
    scales the rate at which the drone aligns with each neighbor.
    """

    def __call__(self, observation: Observation) -> Array:
        """
        Adds no acceleration for a slot reading no air.
        """
        return zeros_like(observation.velocity)

    def aligning(self, observation: Observation) -> Array:
        """
        Leaves the coupling's rates as they stand for a slot reading no air.
        """
        return ones_like(observation.distances)


class Composite(Module):
    """
    The slots the settings nest by name, summed for every drone into the
    rate of its command, beside the radio carrying each drone's state to the
    others and the plant carrying each drone's velocity toward its command.
    """

    cohesion: Component
    """
    The acceleration holding a drone at a spacing from its neighbors.
    """

    contact: Component
    """
    The acceleration pushing a drone away from each of its neighbors.
    """

    coupling: Component
    """
    The rate at which a drone aligns with each neighbor.
    """

    escape: Escape
    """
    The excitable states a drone moves through near the fire, and the zig a
    firing drone runs toward the side the alertness its neighbors report
    falls to, where the slot's push is above 0.
    """

    heading: Heading
    """
    The acceleration turning a drone toward its neighbors.
    """

    noise: Noise
    """
    The random increments on each drone's command and the zig each drone
    starts at the rim or takes up from its neighbors.
    """

    plant: Plant
    """
    The lag and the bounds carrying a drone's velocity toward its command.
    """

    radio: Radio
    """
    The link carrying each drone's state to the others.
    """

    roost: Component
    """
    The acceleration holding a drone over the roost.
    """

    speed: Speed
    """
    The acceleration along a drone's command.
    """

    thermal: Thermal
    """
    The speed and the alignment a drone takes up in air hotter than the
    ambient profile.
    """

    def __call__(self, observation: Observation) -> tuple[Array, Array]:
        """
        Turns the cohesion, the contact, the escape, the noise, and the
        roost through the heading, which reads the weights the coupling
        sets as the thermal slot scales them, then adds the speed slot's and
        the thermal slot's accelerations, or keeps only the part across the
        drone's command where the speed slot holds the speed fixed.

        Returns:
            The rate of the drone's command, in meters per second squared,
            and the rate of change of its spin, in radians per second
            squared.
        """
        weighted = tree_at(
            lambda sensed: sensed.weights,
            observation,
            self.coupling(observation) * self.thermal.aligning(observation)
        )
        turned, spun = self.heading.steered(
            self.cohesion(observation)
            + self.contact(observation)
            + self.escape(observation)
            + self.noise(observation)
            + self.roost(observation),
            weighted
        )
        return (
            across(turned, observation.velocity) if self.speed.fixed
            else turned + self.speed(weighted) + self.thermal(weighted),
            spun
        )

    @property
    def lag_s(self) -> float:
        """
        Reads the age of the delayed velocities the radio carries beside the
        broadcast ones, the longer of the two a heading and a coupling read,
        in seconds.
        """
        return max(self.heading.lag_s, self.coupling.lag_s)

    def diffusion(
        self,
        _           : Array,
        flock       : Flock,
        observation : Observation
    ) -> FunctionLinearOperator:
        """
        Maps the Brownian increments onto every drone's state, none reaching
        a position or a velocity, as the operator a diffrax `ControlTerm`
        reads.

        The noise slot scales the increments of the force and the part of
        each command increment across the command, which the heading splits
        between the command and the spin, and the speed slot scales the part
        along it, while no increment reaches the escape state.
        """
        command, force = vmap(self.noise.amplitudes)(observation)

        def kicked(increments: tuple[Array, Array]) -> Flock:
            """
            Scales and splits the command and force increments.
            """
            motion, noise   = increments
            commands, spins = vmap(self.heading.kicked)(
                command[:, newaxis] * across(motion, observation.velocity),
                observation
            )
            return Flock(
                alarms     = zeros_like(flock.alarms),
                commands   = commands + vmap(self.speed.kicked)(motion, observation),
                forces     = force[:, newaxis] * noise,
                positions  = zeros_like(flock.positions),
                spins      = spins,
                strains    = zeros_like(flock.strains),
                velocities = zeros_like(flock.velocities)
            )

        return FunctionLinearOperator(kicked, flock.increments)

    def drift(self, _: Array, flock: Flock, observation: Observation) -> Flock:
        """
        Computes the rate of change of every drone's state, the vector field
        of a diffrax `ODETerm`, each drone moving over the ground at its
        velocity through the air plus the wind at its position.
        """
        commands, spun = vmap(self)(observation)
        return Flock(
            alarms     = zeros_like(flock.alarms),
            commands   = commands,
            forces     = vmap(self.noise.relaxation)(observation),
            positions  = flock.velocities + observation.wind,
            spins      = spun,
            strains    = zeros_like(flock.strains),
            velocities = self.plant.tracked(flock.commands, flock.velocities)
        )

    def excited(
        self,
        flock       : Flock,
        key         : Array,
        observation : Observation,
        step_s      : float
    ) -> Flock:
        """
        Advances each drone's heat strain and the states the noise slot
        and the escape slot hold on it by one step of `step_s`. The roost
        slot steps the heat strain from what the drone sensed at the step's
        start. The noise's state steps from the state `flock` holds after
        the step, each drone reading one uniform draw from `key`, the
        roost's acceleration on it, and the radio's `delay_s`. The escape's
        state steps from what each drone sensed at the step's start, reading
        two uniform draws from a key `fold_in` derives from `key`.
        """
        return tree_at(
            lambda held: (held.strains, held.alarms, held.forces),
            flock,
            (
                vmap(partial(self.roost.strained, step_s=step_s))(observation),
                vmap(
                    partial(
                        self.escape.excited,
                        delay_s = self.radio.delay_s,
                        step_s  = step_s
                    )
                )(
                    draws = uniform(
                        fold_in(key, 1), (*flock.alarms.shape[:-1], 2)
                    ),
                    observation = observation
                ),
                vmap(
                    partial(
                        self.noise.excited,
                        delay_s = self.radio.delay_s,
                        step_s  = step_s
                    )
                )(
                    draw        = uniform(key, flock.forces.shape[:-1]),
                    observation = tree_at(
                        lambda sensed: sensed.force,
                        observation,
                        flock.forces
                    ),
                    turn = vmap(self.roost)(observation)
                )
            )
        )

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        """
        Reads each slot from the settings field naming it, scaled from
        a starling flock to the plan's launch by `Plan.similarity`, and
        centers the roost slot's band at the launch's height where the
        settings leave it unset.
        """
        composite = cls(
            **{
                slot.name: getattr(settings, slot.name).scaled(settings.plan.similarity)
                for slot in fields(cls)
            }
        )
        return tree_at(
            lambda held: held.roost.height_m,
            composite,
            settings.plan.height_m if settings.roost.height_m is None
            else settings.roost.height_m,
            is_leaf = lambda leaf: leaf is None
        )


def across(accelerations: Array, velocities: Array) -> Array:
    """
    Removes the part of each acceleration along its drone's velocity.
    """
    return accelerations - along(accelerations, velocities)


def along(accelerations: Array, velocities: Array) -> Array:
    """
    Projects each acceleration onto its drone's velocity.
    """
    direction = unit(velocities)
    return (accelerations * direction).sum(-1, keepdims=True) * direction


def closest(count: int, distances: Array) -> tuple[Array, Array]:
    """
    Finds the `count` smallest entries of each row of `distances`, an
    infinite entry marking a column no rank may take.

    Returns:
        The column of each rank, and whether a finite entry fills it.
    """
    nearer, columns = lax.top_k(-distances, count)
    return columns, isfinite(nearer)


def fibonacci_sphere(count: int = 64) -> ndarray:
    """
    Distributes `count` unit ray directions evenly over the unit sphere on
    an antipodally symmetric golden-angle Fibonacci lattice, `(count, 3)`,
    so opposing rays cancel identically on an isotropic cloud.
    """
    if count <= 0 or count % 2:
        raise ValueError(f"count must be a positive even integer, got {count}")

    half  = count // 2
    index = arange(half, dtype="float64") + 0.5
    z     = 1.0 - index / half
    rho   = (1.0 - z * z) ** 0.5
    theta = pi * (1 + 5**0.5) * index
    north = np_stack([rho * cos(theta), rho * sin(theta), z], axis=-1)
    return np_concatenate([north, -north], axis=0).astype("float32")


def geodesic_neighbors(rays: ndarray, count: int = 6) -> ndarray:
    """
    Finds the `count` nearest angular neighbor rays on the sphere for each
    row of `rays`, `(n_rays, count)`.
    """
    dots = (rays @ rays.T).copy()
    fill_diagonal(dots, -2.0)
    return argsort(-dots, axis=1)[:, :count].astype("int32")


def gridded(points: ndarray, range_m: float, slots: int) -> tuple[ndarray, ndarray]:
    """
    Finds the `slots` nearest other drones within `range_m` of each drone on
    a uniform grid of cells `range_m` wide, so each drone measures only the
    drones in its own cell and the 26 around it, the nearer first and the
    lower index first among equals.

    Args:
        points: The positions, `(..., n_drones, 3)`.
        range_m: The cell width and the greatest distance, in meters.
        slots: The number of senders per drone.

    Returns:
        The index of each rank, the drone's own where none fills it, and
        whether a sender fills it, each `(..., n_drones, slots)`.
    """
    clouds = asarray(points)
    drones = clouds.shape[-2]
    batch  = clouds.reshape(-1, drones, 3)
    heard  = zeros((len(batch), drones, slots), bool)
    found  = repeat(arange(drones, dtype="int32")[:, newaxis], slots, 1)
    found  = repeat(found[newaxis], len(batch), 0)
    steps  = array(list(product((-1, 0, 1), repeat=3)))
    for at, cloud in enumerate(batch):
        cells  = floor(cloud / range_m).astype("int64")
        cells -= cells.min(0) - 1
        shape  = cells.max(0) + 2
        keys   = ravel_multi_index(tuple(cells.T), shape)
        order  = argsort(keys, kind="stable")
        beside = ravel_multi_index(tuple((cells[:, newaxis] + steps).T), shape).T
        first  = searchsorted(keys[order], beside, "left")
        sizes  = searchsorted(keys[order], beside, "right") - first
        flat   = sizes.ravel()
        offset = arange(flat.sum()) - repeat(cumsum(flat) - flat, flat)
        sender = order[repeat(first.ravel(), flat) + offset]
        taker  = repeat(arange(drones), sizes.sum(1))
        apart  = norm(cloud[taker] - cloud[sender], axis=1)
        within = (apart <= range_m) & (taker != sender)
        taker, sender, apart = taker[within], sender[within], apart[within]
        ranked               = lexsort((sender, apart, taker))
        taker, sender        = taker[ranked], sender[ranked]
        rank                 = arange(len(taker)) - searchsorted(taker, taker, "left")
        fits                 = rank < slots
        found[at, taker[fits], rank[fits]] = sender[fits]
        heard[at, taker[fits], rank[fits]] = True
    shaped = (*clouds.shape[:-2], drones, slots)
    return found.reshape(shaped), heard.reshape(shaped)


SKY_RAYS: ndarray = fibonacci_sphere(64)
"""
The 64 unit ray directions distributed evenly over the celestial sphere on
a golden-angle Fibonacci lattice.
"""

SKY_NEIGHBORS: ndarray = geodesic_neighbors(SKY_RAYS, 6)
"""
The six nearest angular neighbor rays on the sphere for each direction of
`SKY_RAYS`.
"""


def nearest(count: int, points: Array) -> ndarray:
    """
    Queries each drone's `count` nearest other drones on the host, leaving
    a drone out of its own row even where others sit at its exact position,
    which `KDTree.query` may order ahead of it.

    Args:
        count: The number of neighbors per drone.
        points: The positions, `(..., n_drones, 3)`.

    Returns:
        The indices of each drone's neighbors in the order of their distance,
        `(..., n_drones, count)`.
    """
    clouds = asarray(points)
    drones = clouds.shape[-2]
    own    = arange(drones)[:, newaxis]
    found  = [
        KDTree(cloud).query(cloud, k=count + 1)[1]
        for cloud in clouds.reshape(-1, drones, 3)
    ]
    return asarray(
        [
            take_along_axis(
                row,
                argsort(row == own, axis=1, kind="stable")[:, :count],
                axis = 1
            )
            for row in found
        ]
    ).reshape(*clouds.shape[:-1], count).astype("int32")


def optical_depth(
    bearings      : Array,
    distances     : Array,
    opacity_scale : float,
    radius_m      : float,
    rays          : Array
) -> Array:
    """
    Evaluates the Beer-Lambert radiative-transfer optical depth along each
    direction of `rays` from senders at `bearings` and `distances`, each
    sender subtending angular radius `arctan(radius_m / distance)` with peak
    optical depth `opacity_scale`.
    """
    hyp = hypot(distances, radius_m)
    cap = maximum(radius_m * radius_m / (hyp * (hyp + distances)), 1e-12)
    return opacity_scale * where(
        (distances > 0)[:, newaxis],
        exp(-maximum(1.0 - bearings @ rays.T, 0.0) / cap[:, newaxis]),
        0.0
    ).sum(0)


def torque(accelerations: Array, velocities: Array) -> Array:
    """
    Computes the angular velocity at which each acceleration turns its
    drone's velocity, the cross product of the velocity and the acceleration
    over the squared speed, a stopped drone turning at none.
    """
    return cross(velocities, accelerations) / maximum(
        (velocities**2).sum(-1, keepdims=True),
        finfo(velocities.dtype).tiny
    )


def unit(vectors: Array) -> Array:
    """
    Divides each vector along its last axis by its length, a zero vector
    staying zero.
    """
    lengths = linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / maximum(lengths, finfo(lengths).tiny)


def zorder(points: Array) -> Array:
    """
    Orders the drones along the Z-order curve through `points`, each axis
    cut into 1,024 steps across the drones' extent, so each drone's code
    takes 30 bits within an `int32` and drones near one another mostly sit
    near one another in the order.
    """
    low   = points.min(0)
    span  = points.max(0) - low
    steps = ((points - low) * 1023 / where(span > 0, span, 1)).astype("int32")
    bits  = arange(10)
    return (
        ((steps[..., newaxis] >> bits & 1) << 3 * bits + arange(3)[:, newaxis])
        .sum((-2, -1))
        .argsort()
    )
