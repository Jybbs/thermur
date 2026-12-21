import composite from '../rendered/composite.json' with { type: 'json' }

/**
 * The roost the composite holds the flock over, east and north of its center
 * and its height, in meters, as the package's plan sets it.
 */
export const ROOST = {
  east: composite.roost.center_m[0]!,
  height: composite.roost.height_m ?? composite.plan.center_m[2]!,
  north: composite.roost.center_m[1]!,
  spacing: composite.plan.spacing_m
} as const

/**
 * The seconds between two readings of the live roost flight.
 */
export const EVERY = 0.25

/**
 * What the roost view's measures read at one moment.
 */
export interface Reading {
  height: number
  high: number
  low: number
  polarization: number | null
  seconds: number
  spacing: number
  spread: number | null
}

/**
 * The three measures the roost view holds beneath the flight: polarization,
 * nearest-neighbor spacing, and mean height, with how each is formatted.
 */
export const MEASURES = [
  { key: 'polarization', name: 'Polarization', words: (value: number): string => value.toFixed(2) },
  { key: 'spacing', name: 'Spacing', words: (value: number): string => `${value.toFixed(1)} m` },
  { key: 'height', name: 'Height', words: (value: number): string => `${Math.round(value)} m` }
] as const

export type Measure = (typeof MEASURES)[number]

/**
 * Formats `measure` from `reading`, returning a dash before the first measured
 * reading arrives.
 */
export const said = (measure: Measure, reading: Reading): string => {
  const value = reading[measure.key]
  return value === null || reading.polarization === null ? '–' : measure.words(value)
}

/**
 * Reads the mean distance from each drone to its nearest neighbor, in meters.
 */
export function spacing(positions: Float64Array): number {
  const count = positions.length / 3
  if (count < 2) return 0
  let total = 0
  for (let i = 0; i < count; i++) {
    const a = i * 3
    let least = Infinity
    for (let j = 0; j < count; j++) {
      if (j === i) continue
      const b = j * 3
      const d =
        (positions[a]! - positions[b]!) ** 2 +
        (positions[a + 1]! - positions[b + 1]!) ** 2 +
        (positions[a + 2]! - positions[b + 2]!) ** 2
      if (d < least) least = d
    }
    total += Math.sqrt(least)
  }
  return total / count
}

/**
 * Reads the polarization, the length of the mean of each drone's unit heading,
 * and the spread, the mean angle in degrees between a drone's heading and the
 * flock's, from the displacement of each drone since `before`.
 */
export function headings(now: Float64Array, before: Float64Array): { polarization: number; spread: number } {
  let sx = 0
  let sy = 0
  let sz = 0
  let n = 0
  for (let at = 0; at < now.length; at += 3) {
    const dx = now[at]! - before[at]!
    const dy = now[at + 1]! - before[at + 1]!
    const dz = now[at + 2]! - before[at + 2]!
    const length = Math.hypot(dx, dy, dz)
    if (length === 0) continue
    sx += dx / length
    sy += dy / length
    sz += dz / length
    n++
  }
  const mean = Math.hypot(sx, sy, sz)
  if (n === 0 || mean === 0) return { polarization: 0, spread: 0 }
  let angles = 0
  for (let at = 0; at < now.length; at += 3) {
    const dx = now[at]! - before[at]!
    const dy = now[at + 1]! - before[at + 1]!
    const dz = now[at + 2]! - before[at + 2]!
    const length = Math.hypot(dx, dy, dz)
    if (length === 0) continue
    angles += Math.acos(Math.min(1, Math.max(-1, (dx * sx + dy * sy + dz * sz) / (length * mean))))
  }
  return { polarization: mean / n, spread: ((angles / n) * 180) / Math.PI }
}

/**
 * Reads the flock's mean height above the ground and its lowest and highest
 * drone's height, in meters.
 */
export function height(positions: Float64Array): { height: number; high: number; low: number } {
  const count = positions.length / 3
  if (count === 0) return { height: 0, high: 0, low: 0 }
  let total = 0
  let low = Infinity
  let high = -Infinity
  for (let at = 2; at < positions.length; at += 3) {
    const z = positions[at]!
    total += z
    if (z < low) low = z
    if (z > high) high = z
  }
  return { height: total / count, high, low }
}

/** Upper limit of the altitude scale, in meters. */
export const CEILING = 300

/** Counts drones in ten-meter bands for the altitude profile. */
export function profile(positions: Float64Array): number[] {
  const bins = Array.from({ length: CEILING / 10 }, () => 0)
  for (let i = 2; i < positions.length; i += 3) {
    const band = Math.floor(positions[i]! / 10)
    if (band >= 0 && band < bins.length) bins[band] = bins[band]! + 1
  }
  return bins
}
