import * as common from '../common.ts'
import type { Plane } from './plane.ts'

/**
 * The part of a plane a plume is shaped on: the pixels its hearth stands at,
 * the pixels its sky runs between from `left` to `right` and down from `top`,
 * and the pixels one meter spans.
 */
export type View = Pick<Plane, 'left' | 'ox' | 'oy' | 'right' | 'scale' | 'top'>

/**
 * The plume as the bench holds it: where its diamond stands in the plane's
 * sky, as a share of the sky's width from its west edge and a share of its
 * height down from its top, and how many times as broad as that place makes
 * it the plume is drawn.
 */
export interface Plume {
  across: number
  breadth: number
  down: number
}

/**
 * A plume as it stands on a plane. In pixels: where its diamond stands, how
 * tall it rises, its half-width at the hearth, the half-width it gains per
 * pixel of rise, and how far east its middle leans per pixel of rise. Beside
 * them, how broad it stands against the plume a fire opens in, the share of
 * full its fire burns at, and what the bench reads of it: its height and its
 * breadth in meters and its lean in degrees.
 */
export interface Column {
  breadth_m: number
  burn: number
  flare: number
  foot: number
  girth: number
  height_m: number
  high: number
  lean_deg: number
  slope: number
  x: number
  y: number
}

/**
 * The plume a set fire opens in.
 */
export const PLUME: Plume = { across: 0.6, breadth: 1, down: 0.34 }

/**
 * The plume the diamond's Home key stands over the hearth.
 */
export const UPRIGHT: Plume = { across: 0.5, breadth: 1, down: 0.34 }

/**
 * The bounds the bench holds each measure of the plume to.
 */
export const SHAPE = {
  across: { max: 0.92, min: 0.08 },
  breadth: { max: 1.75, min: 0.55 },
  down: { max: 0.88, min: 0.08 }
} as const

/**
 * How the diamond's place shapes the plume. The plume rises `tall` times as
 * high as the diamond stands, and the diamond's reach east counts against
 * `aside` of the sky's width. Its `foot`, its `flare`, its `girth`, and its
 * `burn` each start from a base and gain by the diamond's reach east and by
 * its height, as shares of the sky, between a least and a most, the foot's
 * most a share of the sky's width. Its middle leans by `bend` times the
 * diamond's reach east over its own height, to `lean` at most, a plume shorter
 * than `short` pixels leaning as one that tall. The bench reads its breadth at
 * `girdle` of its height.
 */
const CROWN = {
  aside: 0.44,
  bend: 0.72,
  burn: { base: 0.55, east: 0.26, least: 0.42, most: 1.55, up: 0.58 },
  flare: { base: 0.15, east: 0.26, least: 0.1, most: 0.58 },
  foot: { base: 15, east: 22, least: 12, most: 0.22, up: 10 },
  girdle: 0.58,
  girth: { base: 0.58, east: 1.18, least: 0.42, most: 2.35, up: 0.34 },
  lean: 0.76,
  short: 76,
  tall: 1.04
} as const

/**
 * Finds the half-width in pixels of `column` at `rise` pixels above the
 * hearth, swelling toward its crown.
 */
export const breadthAt = ({ flare, foot, high }: Pick<Column, 'flare' | 'foot' | 'high'>, rise: number): number => {
  const u = Math.min(1.25, rise / Math.max(36, high))
  return (foot + flare * rise) * (1 + 0.18 * Math.sin(Math.PI * Math.min(1, u * 1.1)))
}

/**
 * The plume's mean displacement east in pixels, before the flame sways.
 */
export const bent = (high: number, slope: number, rise: number): number =>
  slope * rise * (0.55 + 0.55 * Math.min(1.15, rise / Math.max(36, high)))

/**
 * McCaffrey's three centerline fits (NBSIR 79-1910, Table 1) in kelvin,
 * with height in meters divided by the two-fifths power of kilowatts.
 * Their lower envelope joins the fits at their intersections. The bench
 * sets the height where the plume's centerline excess falls to one kelvin.
 */
const PLUME_FACTOR = 21.6

export const released = (height_m: number): number => (height_m ** (5 / 3) / PLUME_FACTOR) ** 1.5 / 1000

/**
 * Estimates excess air temperature in kelvin at a drone's offsets from
 * the hearth in meters. The Gaussian falls to half the centerline rise
 * at the drawn half-width, across both horizontal axes.
 */
export function excess(column: Column, scale: number, east: number, north: number, height: number): number {
  if (height < 0 || scale <= 0 || column.height_m <= 0) return 0
  const rise = height * scale
  const ratio = height / column.height_m
  const center = ratio === 0 ? 797 : Math.min(797, 62.9 / (ratio * PLUME_FACTOR ** 0.6), ratio ** (-5 / 3))
  const across = east * scale - bent(column.high, column.slope, rise)
  const radius = breadthAt(column, rise)
  const squared = (across ** 2 + (north * scale) ** 2) / radius ** 2
  return center * 2 ** -squared
}

/**
 * Shapes `plume` so its diamond stands at the pixels `x` and `y` of `view`,
 * held to the sky's bounds.
 */
export const dragged = (plume: Plume, view: View, x: number, y: number): Plume => ({
  ...plume,
  across: held('across', (x - view.left) / Math.max(1, view.right - view.left)),
  down: held('down', (y - view.top) / Math.max(1, view.oy - view.top))
})

/**
 * Holds `value` to the bounds of the plume's `measure`.
 */
export const held = (measure: keyof Plume, value: number): number =>
  common.clamp(value, SHAPE[measure].min, SHAPE[measure].max)

/**
 * Writes a lean of `degrees` under its sign, east of the hearth the positive
 * way, an upright plume under the sign `upright`.
 */
export const leaned = (degrees: number, upright = ''): string =>
  `${degrees > 0 ? '+' : degrees < 0 ? '−' : upright}${Math.abs(degrees)}°`

/**
 * Stands `plume` on `view`: the diamond where its shares of the sky place it,
 * and the plume its place and its breadth shape beneath it.
 */
export function shaped(plume: Plume, view: View): Column {
  const { aside, bend, burn, flare, foot, girdle, girth, lean, short, tall } = CROWN
  const wide = Math.max(1, view.right - view.left)
  const sky = Math.max(1, view.oy - view.top)
  const x = view.left + plume.across * wide
  const y = view.top + plume.down * sky
  const up = Math.max(0, view.oy - y)
  const east = common.clamp(Math.abs(x - view.ox) / Math.max(1, wide * aside), 0, 1.08)
  const rise = common.clamp(up / Math.max(60, sky), 0.04, 1.02)
  const high = Math.max(30, up * tall)
  const stout = (girth.base + girth.east * east + girth.up * rise) * plume.breadth
  const column = {
    flare: common.clamp((flare.base + flare.east * east) * plume.breadth, flare.least, flare.most),
    foot: common.clamp((foot.base + foot.east * east + foot.up * rise) * plume.breadth, foot.least, wide * foot.most),
    girth: common.clamp(stout, girth.least, girth.most),
    high,
    slope: common.clamp(((x - view.ox) / Math.max(short, high)) * bend, -lean, lean),
    x,
    y
  }
  const meters = Math.max(0.05, view.scale)
  const fed = burn.base + burn.up * rise + burn.east * Math.min(1.4, column.girth - 0.4)
  return {
    ...column,
    breadth_m: Math.round((breadthAt(column, high * girdle) * 2) / meters),
    burn: common.clamp(fed, burn.least, burn.most),
    height_m: Math.round(high / meters),
    lean_deg: Math.round((Math.atan(column.slope) * 180) / Math.PI)
  }
}
