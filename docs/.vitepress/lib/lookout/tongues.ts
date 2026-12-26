/**
 * One tongue of the flame: its layer from the outer sheath inward, how far off
 * the hearth's middle it roots, the shares of the plume's height and half-width
 * it fills, how far its tip curls, and the phase and rate it flickers at.
 */
export interface Tongue {
  curl: number
  layer: number
  offset: number
  phase: number
  rate: number
  reach: number
  width: number
}

/**
 * The flame's tongues layer by layer, the outer sheath first: how many, how far
 * off the hearth's middle they root at most, and the shares of the plume's
 * height and half-width each fills.
 */
const LAYERS = [
  { count: 7, reach: 0.94, spread: 0.76, width: 0.42 },
  { count: 5, reach: 0.74, spread: 0.54, width: 0.34 },
  { count: 3, reach: 0.5, spread: 0.26, width: 0.28 }
] as const

/**
 * Draws every tongue of the flame from `random`, the outer layer first.
 */
export const tonguesOf = (random: () => number): readonly Tongue[] =>
  LAYERS.flatMap(({ count, reach, spread, width }, layer) =>
    Array.from({ length: count }, (_, i) => {
      const offset = spread * ((2 * i) / (count - 1) - 1)
      const edge = 1 - Math.abs(offset) * 0.45
      return {
        curl: (random() * 2 - 1) * 0.8,
        layer,
        offset,
        phase: random() * Math.PI * 2,
        rate: 3.1 + layer + random() * 2,
        reach: reach * (0.76 + 0.24 * edge) * (0.92 + random() * 0.16),
        width: width * (0.7 + 0.3 * edge)
      }
    })
  )
