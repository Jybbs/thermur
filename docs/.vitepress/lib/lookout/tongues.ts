import type { Updraft } from './drafts.ts'

/**
 * One tongue of the flame: its layer from the outer sheath inward, how far off
 * the hearth's middle it roots as a share of the hearth's half-width, the
 * shares of the plume's height and half-width it fills, how far its tip curls,
 * and the phase and rate it flickers at.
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
 * One lick of flame that pinches off the plume's crest and rises: how far off
 * the plume's middle it drifts, the seconds one rise takes, where in a rise it
 * starts, and how large it is drawn.
 */
export interface Lick {
  drift: number
  period: number
  phase: number
  size: number
}

/**
 * The flame's tongues layer by layer, the outer sheath first: where each roots
 * off the hearth's middle, how far its tip curls at most, and how much a
 * tongue's `edge` falls by its distance off the middle. Its rate starts from a
 * base and gains up to a spread, its reach starts from a base and gains by its
 * edge, and its width does the same.
 */
const LAYERS = [
  {
    curl: 0.9,
    edge: 0.42,
    offsets: [-0.74, -0.46, -0.2, 0.02, 0.24, 0.5, 0.76],
    rate: [3.1, 1.9],
    reach: [0.72, 0.32, 0.92, 0.16],
    width: [0.34, 0.14]
  },
  {
    curl: 0.75,
    edge: 0.48,
    offsets: [-0.52, -0.24, 0, 0.26, 0.54],
    rate: [4.1, 2.1],
    reach: [0.58, 0.28, 0.9, 0.18],
    width: [0.26, 0.12]
  },
  {
    curl: 0.5,
    edge: 0.55,
    offsets: [-0.26, 0, 0.26],
    rate: [5, 2.4],
    reach: [0.36, 0.22, 0.9, 0.16],
    width: [0.22, 0.1]
  }
] as const

/**
 * The number of licks that rise off the plume's crest.
 */
const LICKS = 6

/**
 * Draws `lick` rising off the crest of `column` at `t` seconds on the flame's
 * clock, in the fill the canvas holds, a unit gradient that runs from the
 * lick's foot to its tip, at `shown` of full opacity where it is brightest.
 */
export function licked(ctx: CanvasRenderingContext2D, lick: Lick, column: Updraft, t: number, shown: number): void {
  const { drift, period, phase, size } = lick
  const cycle = (t / period + phase) % 1
  const rise = (0.58 + cycle * 0.44) * column.high
  const wide = column.width(rise)
  const rx = Math.max(2.5, wide * 0.105 * size * (1 - 0.55 * cycle))
  const ry = rx * (2.1 + 0.65 * (1 - cycle))
  const sway = Math.sin(t * 5.4 + phase) * rx * 0.45
  const long = Math.hypot(sway, ry * 1.85)
  ctx.save()
  ctx.globalAlpha = Math.sin(Math.PI * cycle) * shown
  ctx.translate(column.center(rise) + drift * wide * (0.38 + 0.32 * cycle), column.oy - rise)
  ctx.rotate(Math.atan(column.slope) * 0.72 + Math.sin(t * 4.2 + phase) * 0.22)
  ctx.beginPath()
  ctx.moveTo(sway, -ry)
  ctx.bezierCurveTo(rx * 0.95, -ry * 0.25, rx * 0.8, ry * 0.65, 0, ry * 0.8)
  ctx.bezierCurveTo(-rx * 0.8, ry * 0.65, -rx * 0.95, -ry * 0.25, sway, -ry)
  ctx.closePath()
  ctx.translate(0, ry * 0.85)
  ctx.rotate(Math.atan2(sway, ry * 1.85))
  ctx.scale(long, long)
  ctx.fill()
  ctx.restore()
}

/**
 * Draws the licks that rise off the flame's crest from `random`.
 */
export const licksOf = (random: () => number): readonly Lick[] =>
  Array.from({ length: LICKS }, () => ({
    drift: (random() * 2 - 1) * 0.72,
    period: 1.05 + random() * 0.75,
    phase: random() * 4,
    size: 0.65 + random() * 0.55
  }))

/**
 * Draws every tongue of the flame from `random`, the outer layer first, each
 * tongue's curl, rate, phase, and reach in that order.
 */
export const tonguesOf = (random: () => number): readonly Tongue[] =>
  LAYERS.flatMap((layer, index) =>
    layer.offsets.map(offset => {
      const edge = 1 - Math.abs(offset) * layer.edge
      const curl = (random() * 2 - 1) * layer.curl
      const rate = layer.rate[0] + random() * layer.rate[1]
      const phase = random() * Math.PI * 2
      const reach = (layer.reach[0] + layer.reach[1] * edge) * (layer.reach[2] + random() * layer.reach[3])
      return { curl, layer: index, offset, phase, rate, reach, width: layer.width[0] + layer.width[1] * edge }
    })
  )
