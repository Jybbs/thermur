import { type Model, TINY } from './slots.ts'

/**
 * The scale of the Gaussian reference cloud at the plan's spacing, its
 * vertical deviation, and the height of the launch and the roost's band at
 * this flock size.
 */
export function cloud(plan: Model['plan'], count: number): { depth: number; height: number; scale: number } {
  const { axes, center_m, clearance_sd, spacing_m } = plan
  const volume = (4 * Math.PI * axes[0]! * axes[1]! * axes[2]!) / 3
  const scale = spacing_m * Math.cbrt(count / volume)
  const depth = axes[2]! * scale
  return { depth, height: Math.max(center_m[2]!, clearance_sd * depth), scale }
}

/**
 * Places each drone of a uniform launch inside the unit ball, as the
 * package's plan places it, inside an ellipsoid of `semiaxes` meters. Twice
 * as many candidates as drones are drawn, each the first three of five
 * Gaussian draws divided by the length of all five, its radius then moved so
 * that the density falls from the border inward as `sparseness_m` sets. A
 * candidate with any earlier one inside its clear distance, longer along the
 * course by `stretch`, is passed over, and the first candidates left are the
 * drones, filled out in the order drawn where too few are left.
 */
function borne(normal: () => number, plan: Model['plan'], count: number, semiaxes: number[]): Float64Array {
  const { exclusion_m, similarity_per_m, spacing_m, sparseness_m, stretch } = plan
  const [border, center] = sparseness_m as [number, number]
  const shells = Array.from({ length: 257 }, (_, at) => at / 256)
  const density = shells.map(shell => shell ** 2 / (center - (center - border) * shell) ** 3)
  const held = [0]
  for (let at = 1; at < shells.length; at++) held.push(held[at - 1]! + density[at]! + density[at - 1]!)

  const points = new Float64Array(6 * count)
  for (let at = 0; at < points.length; at += 3) {
    const x = normal()
    const y = normal()
    const z = normal()
    const length = Math.max(Math.hypot(x, y, z, normal(), normal()), TINY)
    const radius = Math.hypot(x, y, z) / length
    const share = radius ** 3 * held.at(-1)!
    const above = Math.max(
      1,
      held.findIndex(value => value >= share)
    )
    const part = (share - held[above - 1]!) / (held[above]! - held[above - 1]!)
    const moved = shells[above - 1]! + part * (shells[above]! - shells[above - 1]!)
    const factor = moved / Math.max(radius, TINY) / length
    points.set([x * factor, y * factor, z * factor], at)
  }

  const clear = similarity_per_m * spacing_m * exclusion_m
  const scaled = points.map((value, at) => (value * semiaxes[at % 3]!) / (at % 3 === 0 ? stretch : 1))
  const kept: number[] = []
  const passed: number[] = []
  for (let drawn = 0; drawn < 2 * count && kept.length < count; drawn++) {
    let near = false
    for (let other = 0; other < drawn && !near; other++) {
      near =
        Math.hypot(
          scaled[3 * drawn]! - scaled[3 * other]!,
          scaled[3 * drawn + 1]! - scaled[3 * other + 1]!,
          scaled[3 * drawn + 2]! - scaled[3 * other + 2]!
        ) < clear
    }
    ;(near ? passed : kept).push(drawn)
  }

  const drones = new Float64Array(3 * count)
  ;[...kept, ...passed]
    .slice(0, count)
    .forEach((drawn, drone) => drones.set(points.subarray(3 * drawn, 3 * drawn + 3), 3 * drone))
  return drones
}

/**
 * Launches a flock around the plan's center as the package's plan launches
 * one. A uniform launch places its drones as `borne` does inside an
 * ellipsoid holding the cube of the launch's spacing per drone, and a
 * Gaussian one draws three offsets per drone at the reference cloud's scale.
 * The ellipsoid has the plan's proportions along the course, across it, and
 * up. Both launches use the reference height, clip the horizontal offset at
 * `reach_m`, and set any drone drawn below ground on the ground, climbing.
 */
export function launched(
  normal: () => number,
  plan: Model['plan'],
  positions: Float64Array,
  velocities: Float64Array
): void {
  const { axes, center_m, course_deg, cruise_m_s, reach_m, scatter_deg, uniform } = plan
  const count = positions.length / 3
  const { height, scale } = cloud(plan, count)
  const radius = uniform ? scale * (spaced(plan) / plan.spacing_m) : scale
  const drawn = uniform
    ? borne(
        normal,
        plan,
        count,
        axes.map(axis => axis * radius)
      )
    : Float64Array.from(positions, () => normal())
  const course = (course_deg * Math.PI) / 180
  const scatter = (scatter_deg * Math.PI) / 180
  const cos = Math.cos(course)
  const sin = Math.sin(course)
  for (let at = 0; at < positions.length; at += 3) {
    const long = drawn[at]! * axes[0]! * radius
    const wide = drawn[at + 1]! * axes[1]! * radius
    const clip = Math.min(1, reach_m / Math.max(Math.hypot(long, wide), Number.MIN_VALUE))
    const along = long * clip
    const across = wide * clip
    positions[at] = center_m[0]! + along * cos - across * sin
    positions[at + 1] = center_m[1]! + along * sin + across * cos
    positions[at + 2] = Math.max(height + drawn[at + 2]! * axes[2]! * radius, 0)
  }
  for (let at = 0; at < velocities.length; at += 3) {
    const x = cos + normal() * scatter
    const y = sin + normal() * scatter
    const z = normal() * scatter
    const speed = cruise_m_s / Math.hypot(x, y, z)
    velocities[at] = x * speed
    velocities[at + 1] = y * speed
    velocities[at + 2] = (positions[at + 2] === 0 ? Math.abs(z) : z) * speed
  }
}

/**
 * Reads the uniform launch's spacing as the package's plan reads it, the
 * cube root of the volume per bird at the starling flock's density, scaled
 * by the factor the plan's spacing sets.
 */
export function spaced(plan: Model['plan']): number {
  const { density_per_m3, similarity_per_m, spacing_m } = plan
  return similarity_per_m * spacing_m * Math.cbrt(1 / density_per_m3)
}
