import { tracedGlyphs } from '../canvas/marks.ts'
import { fontStack } from '../identity.ts'
import source from '../rendered/identity.json' with { type: 'json' }
import type { DroneSnap, WaveFrame } from './data.ts'
import { FRONT, SWEEP } from './sweep.ts'

/**
 * Layer currently isolated via the hover-KEY popover, or `all` when every
 * layer draws at full strength.
 */
export type LayerFocus = 'all' | 'ctrl' | 'fire' | 'heat'

/**
 * The ground covered by the drawing, in meters east of the domain's western
 * edge and above the ground.
 */
export interface Extent {
  east: readonly [number, number]
  top: number
}

/**
 * Theme-resolved ink palette and geometry for one canvas frame.
 */
interface PaintContext {
  aCtrl: number
  aFire: number
  aHeat: number
  bg: string
  ctrl: string
  dark: boolean
  focus: LayerFocus
  groundY: number
  h: number
  ink: string
  mono: string
  mute: string
  rule: string
  sx: (meters: number) => number
  sz: (meters: number) => number
  vir: string
  virHi: string
  w: number
  warm: string
}

/**
 * The excess temperatures whose edges the drawing marks ahead of the front,
 * in kelvin.
 */
export const HEAT_K = [2, 6, 12] as const

/**
 * The baseline of the highest heat edge's label, in pixels below the top of the
 * drawing, which clears the badges laid over the sky.
 */
const HEAT_LABEL_Y = 46

/**
 * Indices of the widest-winged traced starling glyphs from Thermur's brand
 * mark so every bird silhouette reads cleanly in the side-elevation view.
 */
const WIDE_INDICES = [12, 14, 15, 16, 17, 18, 19, 20, 21, 23, 26] as const

/**
 * The extent holding every recorded position of every flight and each front
 * from the western edge to where the recording last places it in view.
 */
export const EXTENT: Extent = (() => {
  let west = 0
  let east = 0
  let top = 0
  for (const row of SWEEP) {
    for (const path of [row.fire, row.thermal]) {
      for (const moment of path.track) {
        for (let at = 0; at < moment.length; at += 3) {
          west = Math.min(west, moment[at]!)
          east = Math.max(east, moment[at]!)
          top = Math.max(top, moment[at + 1]!)
        }
      }
    }
  }
  return { east: [west, east], top: top * 1.1 }
})()

/**
 * Cached `Path2D` instances built lazily in the browser so server-side
 * rendering under Node never touches `Path2D`.
 */
let cachedGlyphs: readonly Path2D[] | null = null

/**
 * Returns the widest-winged traced starling `Path2D` silhouettes, building
 * them once on first canvas paint.
 */
function wideGlyphs(): readonly Path2D[] {
  if (cachedGlyphs !== null) return cachedGlyphs
  const all = tracedGlyphs(source)
  const picks = WIDE_INDICES.map(index => all[index]).filter((path): path is string => typeof path === 'string')
  cachedGlyphs = (picks.length > 0 ? picks : all).map(path => new Path2D(path))
  return cachedGlyphs
}

/**
 * Finds how far ahead of the front the air holds `kelvin` of excess, in
 * meters, negative behind it.
 */
export const heatReach = (kelvin: number): number => FRONT.edgeM * Math.atanh(1 - (2 * kelvin) / FRONT.anomalyK)

/**
 * Picks the smallest of a 1, 2, 5 step leaving at most five marks across
 * `span`.
 */
export function markStep(span: number): number {
  const decade = 10 ** Math.floor(Math.log10(span / 5))
  return [1, 2, 5, 10].map(step => step * decade).find(step => span / step <= 5)!
}

/**
 * Builds the geometry and palette context for one frame.
 */
function buildContext(w: number, h: number, dark: boolean, focus: LayerFocus): PaintContext {
  const [west, east] = EXTENT.east
  const groundY = h - 24
  return {
    aCtrl: focus === 'all' || focus === 'ctrl' ? (dark ? 0.72 : 0.68) : 0.14,
    aFire: focus === 'all' || focus === 'fire' ? 1 : 0.16,
    aHeat: focus === 'all' || focus === 'heat' ? 1 : 0.2,
    bg: dark ? '#141418' : '#f8f7f5',
    ctrl: dark ? '#6f8ad0' : '#405aa0',
    dark,
    focus,
    groundY,
    h,
    ink: dark ? '#f2f1ee' : '#17171b',
    mono: `500 9px ${fontStack(source.faces.mono)}`,
    mute: dark ? '#a6a5a4' : '#5b5b5e',
    rule: dark ? '#2d2d33' : '#d8d6d2',
    sx: meters => 24 + ((meters - west) / (east - west)) * (w - 40),
    sz: meters => groundY - (meters / EXTENT.top) * (groundY - 16),
    vir: dark ? '#43a67d' : '#1e9167',
    virHi: dark ? '#65c99f' : '#116d4c',
    w,
    warm: dark ? '#c38243' : '#995500'
  }
}

/**
 * Draws the background fill, the altitude hairlines, the distance ticks, and
 * the ground.
 */
function drawBackdrop(ctx: CanvasRenderingContext2D, pc: PaintContext): void {
  const { bg, dark, groundY, h, mono, mute, rule, sx, sz, w } = pc
  const [west, east] = EXTENT.east
  ctx.fillStyle = bg
  ctx.fillRect(0, 0, w, h)
  ctx.strokeStyle = rule
  ctx.lineWidth = 0.8
  ctx.font = mono
  const rise = markStep(EXTENT.top)
  for (let height = rise; height < EXTENT.top; height += rise) {
    const y = sz(height)
    ctx.globalAlpha = dark ? 0.45 : 0.6
    ctx.beginPath()
    ctx.moveTo(40, y)
    ctx.lineTo(w - 12, y)
    ctx.stroke()
    ctx.globalAlpha = 1
    ctx.fillStyle = mute
    ctx.fillText(`${height}M`, 8, y + 3)
  }
  ctx.lineWidth = 1.2
  ctx.beginPath()
  ctx.moveTo(8, groundY)
  ctx.lineTo(w - 10, groundY)
  ctx.stroke()
  const run = markStep(east - west)
  ctx.fillStyle = mute
  ctx.lineWidth = 1
  for (let meters = Math.ceil(west / run) * run; meters < east; meters += run) {
    const x = sx(meters)
    ctx.beginPath()
    ctx.moveTo(x, groundY)
    ctx.lineTo(x, groundY + 4)
    ctx.stroke()
    ctx.fillText(`${meters}M`, x - 11, groundY + 15)
  }
}

/**
 * Shades the heated air west of each marked excess about the front at `frontX`,
 * the front's excess being uniform with height.
 */
function drawHeat(ctx: CanvasRenderingContext2D, frontX: number, pc: PaintContext): void {
  const { aHeat, dark, focus, groundY, mono, sx, warm, w } = pc
  const left = sx(EXTENT.east[0])
  ctx.font = mono
  HEAT_K.forEach((kelvin, index) => {
    const edge = Math.max(left, Math.min(w - 16, sx(frontX + heatReach(kelvin))))
    ctx.globalAlpha = (dark ? 0.08 : 0.06) * aHeat
    ctx.fillStyle = warm
    ctx.fillRect(left, 16, edge - left, groundY - 16)
    ctx.globalAlpha = (dark ? 0.5 : 0.42) * aHeat
    ctx.strokeStyle = warm
    ctx.lineWidth = focus === 'heat' ? 1.5 : 1
    ctx.setLineDash([4, 4])
    ctx.beginPath()
    ctx.moveTo(edge, 16)
    ctx.lineTo(edge, groundY)
    ctx.stroke()
    ctx.setLineDash([])
    ctx.globalAlpha = 0.9 * aHeat
    ctx.fillText(`+${kelvin}K`, edge + 2, HEAT_LABEL_Y + (HEAT_K.length - 1 - index) * 11)
  })
  ctx.globalAlpha = 1
}

/**
 * Draws the thermal-only control flock as curved M-wing outlines.
 */
function drawControl(ctx: CanvasRenderingContext2D, control: readonly DroneSnap[], pc: PaintContext): void {
  const { aCtrl, ctrl, sx, sz, w } = pc
  const size = w < 480 ? 5 : 6.4
  ctx.strokeStyle = ctrl
  ctx.lineWidth = w < 480 ? 1.2 : 1.4
  ctx.globalAlpha = aCtrl
  ctx.lineCap = 'round'
  ctx.lineJoin = 'round'
  for (const drone of control) {
    ctx.save()
    ctx.translate(sx(drone.x), sz(drone.z))
    ctx.rotate(Math.atan2(-drone.dz, Math.abs(drone.dx)) * (drone.dx < 0 ? -1 : 1))
    ctx.beginPath()
    ctx.moveTo(-size * 1.15, size * 0.34)
    ctx.bezierCurveTo(-size * 0.75, -size * 0.62, -size * 0.22, -size * 0.56, 0, size * 0.14)
    ctx.bezierCurveTo(size * 0.26, -size * 0.56, size * 0.78, -size * 0.66, size * 1.18, -size * 0.08)
    ctx.stroke()
    ctx.restore()
  }
  ctx.globalAlpha = 1
}

/**
 * Draws the fire flock as Thermur's traced starling silhouettes, each facing
 * the way it travels and inked by its alarm state.
 */
function drawFireBirds(ctx: CanvasRenderingContext2D, drones: readonly DroneSnap[], pc: PaintContext): void {
  const { aFire, ink, mute, sx, sz, vir, virHi, w } = pc
  const glyphs = wideGlyphs()
  const birdLen = w < 480 ? 9.5 : 12.5
  const inks = [ink, vir, virHi, mute] as const
  drones.forEach((drone, index) => {
    const len = birdLen * (drone.state === 2 ? 1.18 : 1)
    const facing = drone.dx < 0 ? -1 : 1
    ctx.save()
    ctx.globalAlpha = aFire
    ctx.translate(sx(drone.x), sz(drone.z))
    ctx.rotate(Math.atan2(-drone.dz, Math.abs(drone.dx)) * facing)
    ctx.scale(len * facing, len)
    ctx.fillStyle = inks[drone.state]
    ctx.fill(glyphs[index % glyphs.length]!)
    ctx.restore()
  })
}

/**
 * Paints one frame of the side view of the recorded flights onto `canvas`.
 */
export function drawEscapeCanvas(canvas: HTMLCanvasElement, frame: WaveFrame, dark: boolean, focus: LayerFocus): void {
  const rect = canvas.getBoundingClientRect()
  if (rect.width <= 0 || rect.height <= 0) return

  const dpr = Math.min(2, window.devicePixelRatio || 1)
  const pw = Math.round(rect.width * dpr)
  const ph = Math.round(rect.height * dpr)
  if (canvas.width !== pw || canvas.height !== ph) {
    canvas.width = pw
    canvas.height = ph
  }
  const ctx = canvas.getContext('2d')
  if (ctx === null) return

  ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
  const pc = buildContext(rect.width, rect.height, dark, focus)
  drawBackdrop(ctx, pc)
  drawHeat(ctx, frame.frontX, pc)
  drawControl(ctx, frame.control, pc)
  drawFireBirds(ctx, frame.drones, pc)
}
