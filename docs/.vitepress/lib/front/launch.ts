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
 * Launches a flock around the plan's center as the package's plan launches
 * one. For a uniform launch the first three of five Gaussian draws divided
 * by the length of all five give a uniform point in the unit ball. The
 * ellipsoid has the plan's proportions along the course, across it, and up,
 * and holds the cube of the interpolated spacing per drone. Both launches
 * use the reference height, clip the horizontal offset at `reach_m`, and
 * set any drone drawn below ground on the ground, climbing.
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
  const radius = uniform ? scale * (spaced(plan, count) / plan.spacing_m) : scale
  const course = (course_deg * Math.PI) / 180
  const scatter = (scatter_deg * Math.PI) / 180
  const cos = Math.cos(course)
  const sin = Math.sin(course)
  for (let at = 0; at < positions.length; at += 3) {
    const x = normal()
    const y = normal()
    const z = normal()
    const factor = uniform ? radius / Math.max(Math.hypot(x, y, z, normal(), normal()), TINY) : radius
    const long = x * axes[0]! * factor
    const wide = y * axes[1]! * factor
    const clip = Math.min(1, reach_m / Math.max(Math.hypot(long, wide), Number.MIN_VALUE))
    const along = long * clip
    const across = wide * clip
    positions[at] = center_m[0]! + along * cos - across * sin
    positions[at + 1] = center_m[1]! + along * sin + across * cos
    positions[at + 2] = Math.max(height + z * axes[2]! * factor, 0)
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
 * Reads the launch's spacing at a flock of `count` drones as the package's
 * plan reads it, the plan's spacing times the multiple its `spacings` set,
 * linear in the logarithm of the size between two of them and flat past
 * either end.
 */
export function spaced(plan: Model['plan'], count: number): number {
  const { spacing_m, spacings } = plan
  const above = spacings.findIndex(([drones]) => drones! >= count)
  if (above <= 0) return spacing_m * spacings.at(above)![1]!
  const [low, lower] = spacings[above - 1]!
  const [high, upper] = spacings[above]!
  const share = Math.log(count / low!) / Math.log(high! / low!)
  return spacing_m * (lower! + share * (upper! - lower!))
}
