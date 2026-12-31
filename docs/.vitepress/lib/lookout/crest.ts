import * as common from '../common.ts'
import type { Plume } from './blaze.ts'
import type { Plane } from './plane.ts'

/**
 * The part of a plane a crest is placed by: the pixels its hearth stands at
 * and the pixels one meter spans.
 */
export type View = Pick<Plane, 'ox' | 'oy' | 'scale'>

/**
 * How far east of the hearth the crest stands, as a multiple of the lean's
 * tangent times the height, the bend `Blaze` gives the flame at its full
 * height.
 */
const BEND = 1.1

/**
 * The bounds and the step the bench holds each measure of the plume to, in
 * meters and in degrees, the widest lean keeping the tallest plume's crest on
 * the plane.
 */
export const SHAPE = {
  breadth_m: { max: 700, min: 150, step: 5 },
  height_m: { max: 1200, min: 200, step: 5 },
  lean_deg: { max: 35, min: -35, step: 1 }
} as const

/**
 * Finds the pixels the crest of `plume` stands at over the hearth of `view`.
 */
export const crest = (plume: Plume, view: View): { x: number; y: number } => {
  const high = plume.height_m * view.scale
  return { x: view.ox + Math.tan((plume.lean_deg * Math.PI) / 180) * high * BEND, y: view.oy - high }
}

/**
 * Shapes `plume` so its crest stands at the pixels `x` and `y` of `view`, its
 * height and its lean each held to their bounds.
 */
export const dragged = (plume: Plume, view: View, x: number, y: number): Plume => {
  const height_m = held('height_m', (view.oy - y) / view.scale)
  const lean = Math.atan((x - view.ox) / (height_m * view.scale * BEND))
  return { ...plume, height_m, lean_deg: held('lean_deg', (lean * 180) / Math.PI) }
}

/**
 * Holds `value` to the bounds and the step of the plume's `measure`.
 */
export const held = (measure: keyof Plume, value: number): number => {
  const { max, min, step } = SHAPE[measure]
  return common.clamp(Math.round(value / step) * step, min, max)
}

/**
 * Writes a lean of `degrees` under its sign, east of the hearth the positive
 * way.
 */
export const leaned = (degrees: number): string => `${degrees > 0 ? '+' : degrees < 0 ? '−' : ''}${Math.abs(degrees)}°`
