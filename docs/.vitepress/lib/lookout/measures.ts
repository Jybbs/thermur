import { TINY } from '../front/slots.ts'

/**
 * Measures the polarization of the drones flying at `velocities`, as the
 * package's `Flock` computes it: the length of the mean heading, from zero for
 * headings that cancel to one for a flock flying as one. Each drone's east,
 * north, and height sit at three places of the velocities.
 */
export function polarization(velocities: ArrayLike<number>): number {
  let x = 0,
    y = 0,
    z = 0
  for (let at = 0; at < velocities.length; at += 3) {
    const speed = Math.max(Math.hypot(velocities[at]!, velocities[at + 1]!, velocities[at + 2]!), TINY)
    x += velocities[at]! / speed
    y += velocities[at + 1]! / speed
    z += velocities[at + 2]! / speed
  }
  return Math.hypot(x, y, z) / Math.max(velocities.length / 3, 1)
}
