import source from '../rendered/composite.json' with { type: 'json' }

/**
 * The default slots and the fields of the plan `mise render` writes out of the
 * package's settings, each slot under its kind. A null height follows the
 * launch at the drawing's own flock size.
 */
export type Model = Omit<typeof source, 'roost'> & {
  roost: Omit<typeof source.roost, 'height_m'> & { height_m: number | null }
}

/**
 * The roost's disk and height a drawing places, its center east and north and
 * its radius and height in meters.
 */
export type Place = { center_m: [number, number]; height_m: number; radius_m: number }

/**
 * The smallest positive single-precision value, which a length divides by in
 * place of zero, as the package's `unit` takes it.
 */
export const TINY = 1.1754944e-38

/**
 * Shortens the horizontal part of the vector at `at` of `vectors` to at most
 * `level`, keeping its direction, and clips its vertical part between `low`
 * and `high`, as the package's `capped` does.
 */
export function capped(vectors: Float64Array, at: number, high: number, level: number, low: number): void {
  const share = Math.min(1, level / Math.max(Math.hypot(vectors[at]!, vectors[at + 1]!), TINY))
  vectors[at] = vectors[at]! * share
  vectors[at + 1] = vectors[at + 1]! * share
  vectors[at + 2] = Math.min(Math.max(vectors[at + 2]!, low), high)
}

/**
 * Starts, copies, or counts down the zig `forces` holds at `at` after one step,
 * as the package's `Zig` does, where `turns` holds the roost's acceleration and
 * `before` the command as the step began, each at `at`:
 *
 * - A resting drone the roost turns at least as hard as the zig pushes starts
 *   one away from the rim, due once its reaction time passes
 * - A resting drone whose `draw` falls under the chance its `zigs` zigging
 *   neighbors give starts one toward the side `sides` sums, due once its
 *   reaction and cue times less the radio's delay pass
 * - Any other drone counts its zig down by one step
 */
export function excited(
  forces: Float64Array,
  at: number,
  before: Float64Array,
  draw: number,
  model: Model,
  sides: number,
  turns: Float64Array,
  zigs: number
): void {
  const { noise, plan, radio } = model
  const countdown = forces[at]!
  const start = noise.refractory_s + noise.side_s + noise.back_s
  const hazard = -Math.log1p(-noise.branching / plan.neighbors) / (noise.side_s + noise.back_s)
  const resting = countdown <= 0
  const walled = resting && Math.hypot(turns[at]!, turns[at + 1]!) >= noise.accel_m_s2
  if (walled) {
    forces[at] = start + noise.reaction_s
    forces[at + 1] = turns[at + 1]! * before[at]! - turns[at]! * before[at + 1]! >= 0 ? 1 : -1
  } else if (resting && draw < -Math.expm1(-hazard * zigs * plan.step_s)) {
    forces[at] = start + Math.max(noise.reaction_s + noise.cue_s - radio.delay_s, 0)
    forces[at + 1] = sides >= 0 ? 1 : -1
  } else {
    forces[at] = Math.max(countdown - plan.step_s, 0)
  }
}

/**
 * Writes the roost's acceleration on the drone at `at` of `positions` and
 * `commands` into `into` at the same place: the pull toward the band about the
 * height `place` sets, damped against its climb, and outside the inner free
 * disk of `free_share` of the turning radius, the smooth chiral orbital return
 * ramping quadratically up to the bound at the turning radius and beyond, as
 * the package's `Home` gives.
 */
export function home(
  at: number,
  commands: Float64Array,
  into: Float64Array,
  place: Place,
  positions: Float64Array,
  roost: Model['roost']
): void {
  const { center_m, height_m, radius_m } = place
  const half = roost.band_m / 2
  const away = positions[at + 2]! - height_m
  const gx = commands[at]!,
    gy = commands[at + 1]!
  const ox = positions[at]! - center_m[0],
    oy = positions[at + 1]! - center_m[1]
  const radius = Math.hypot(ox, oy)
  const squared = gx * gx + gy * gy
  const turning = Math.max(radius_m - (2 * squared) / roost.bound_m_s2, 0)
  const free = roost.free_share * turning
  if (radius > free) {
    const span = Math.max(turning - free, TINY)
    const progress = Math.min(Math.max((radius - free) / span, 0), 1)
    const strength = roost.bound_m_s2 * progress * progress
    const invRadius = 1 / Math.max(radius, TINY)
    const rx = ox * invRadius,
      ry = oy * invRadius
    const invGround = 1 / Math.max(Math.sqrt(squared), TINY)
    const hx = gx * invGround,
      hy = gy * invGround
    const outwardness = 0.5 * (1 + rx * hx + ry * hy)
    const swirl = roost.orbit * outwardness
    const dx = -rx - swirl * ry
    const dy = -ry + swirl * rx
    const invDir = 1 / Math.max(Math.hypot(dx, dy), TINY)
    const ux = dx * invDir,
      uy = dy * invDir
    const along = ux * hx + uy * hy
    into[at] = strength * (ux - along * hx)
    into[at + 1] = strength * (uy - along * hy)
  } else {
    into[at] = 0
    into[at + 1] = 0
  }
  into[at + 2] =
    -roost.stiffness_per_s2 * (away - Math.min(Math.max(away, -half), half)) -
    2 * Math.sqrt(roost.stiffness_per_s2) * commands[at + 2]!
}

/**
 * Tells whether a drone holding `countdown` is within the first `share` of the
 * push to its side the zig `noise` sets.
 */
export const cresting = ({ back_s, refractory_s, side_s }: Model['noise'], countdown: number, share: number): boolean =>
  countdown > refractory_s + back_s + side_s * (1 - share) && countdown <= refractory_s + back_s + side_s

/**
 * Tells whether a drone holding `countdown` pushes to its side or back under
 * the zig `noise` sets.
 */
export const zigging = ({ back_s, refractory_s, side_s }: Model['noise'], countdown: number): boolean =>
  countdown > refractory_s && countdown <= refractory_s + side_s + back_s
