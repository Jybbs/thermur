import type { Model } from './slots.ts'

/**
 * The scale of the launch ellipsoid, its vertical deviation, and the height
 * of the launch and the roost's band at this flock size.
 */
export function cloud(plan: Model['plan'], count: number): { depth: number, height: number, scale: number } {
  const { axes, center_m, clearance_sd, spacing_m } = plan
  const volume = 4 * Math.PI * axes[0]! * axes[1]! * axes[2]! / 3
  const scale  = spacing_m * Math.cbrt(count / volume)
  const depth  = axes[2]! * scale
  return { depth, height: Math.max(center_m[2]!, clearance_sd * depth), scale }
}

/**
 * Launches a flock around the plan's center as the package's plan launches
 * one, in a Gaussian cloud whose length, width, and depth the plan's axes set
 * along the course, across it, and up, holding the plan's spacing cubed for
 * each drone, its height raised to `clearance_sd` deviations of its depth
 * where that clears the center's, its offset from the center clipped to the
 * plan's `reach_m` horizontally, and any drone drawn under the ground set on
 * it, each flying the course within its scatter at the cruise speed and
 * climbing where it was drawn under the ground, every draw from `normal`.
 * Each drone's east, north, and height go to three places of `positions`, and
 * its velocity likewise to `velocities`.
 */
export function launched(
  normal     : () => number,
  plan       : Model['plan'],
  positions  : Float64Array,
  velocities : Float64Array
): void {
  const { axes, center_m, course_deg, cruise_m_s, reach_m, scatter_deg } = plan
  const { depth, height, scale } = cloud(plan, positions.length / 3)
  const course  = course_deg * Math.PI / 180
  const scatter = scatter_deg * Math.PI / 180
  const cos     = Math.cos(course)
  const sin     = Math.sin(course)
  for (let at = 0; at < positions.length; at += 3) {
    const drawn       = normal() * axes[0]! * scale
    const wide        = normal() * axes[1]! * scale
    const clip        = Math.min(1, reach_m / Math.max(Math.hypot(drawn, wide), Number.MIN_VALUE))
    const along       = drawn * clip
    const across      = wide * clip
    positions[at]     = center_m[0]! + along * cos - across * sin
    positions[at + 1] = center_m[1]! + along * sin + across * cos
    positions[at + 2] = Math.max(height + normal() * depth, 0)
  }
  for (let at = 0; at < velocities.length; at += 3) {
    const x     = cos + normal() * scatter
    const y     = sin + normal() * scatter
    const z     = normal() * scatter
    const speed = cruise_m_s / Math.hypot(x, y, z)
    velocities[at]     = x * speed
    velocities[at + 1] = y * speed
    velocities[at + 2] = (positions[at + 2] === 0 ? Math.abs(z) : z) * speed
  }
}
