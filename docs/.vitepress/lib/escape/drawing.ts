import { tracedGlyphs }             from '../canvas/marks.ts'
import { fontStack }                from '../identity.ts'
import source                       from '../rendered/identity.json' with { type: 'json' }
import type { DroneSnap, WaveFrame } from './data.ts'

/**
 * Layer currently isolated via the hover-KEY popover, or `all` when every
 * layer draws at full strength.
 */
export type LayerFocus = 'all' | 'ctrl' | 'fire' | 'updraft'

/**
 * Theme-resolved ink palette and geometry for one canvas frame.
 */
interface PaintContext {
  aCtrl   : number
  aFire   : number
  aUp     : number
  bg      : string
  ctrl    : string
  dark    : boolean
  focus   : LayerFocus
  fx      : number
  groundY : number
  h       : number
  ink     : string
  mono    : string
  mute    : string
  rule    : string
  sx      : (meters: number) => number
  vir     : string
  virHi   : string
  w       : number
  warm    : string
}

/**
 * Indices of the widest-winged traced starling glyphs from Thermur's brand
 * mark so every bird silhouette reads cleanly in the side-elevation view.
 */
const WIDE_INDICES = [12, 14, 15, 16, 17, 18, 19, 20, 21, 23, 26] as const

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
  const all   = tracedGlyphs(source)
  const picks = WIDE_INDICES
    .map(index => all[index])
    .filter((path): path is string => typeof path === 'string')
  cachedGlyphs = (picks.length > 0 ? picks : all).map(path => new Path2D(path))
  return cachedGlyphs
}

/**
 * Builds the geometry and palette context for one frame.
 */
function buildContext(w: number, h: number, frontX: number, dark: boolean, focus: LayerFocus): PaintContext {
  const sx = (meters: number) => 24 + (meters / 415) * (w - 40)
  return {
    aCtrl   : focus === 'all' || focus === 'ctrl' ? (dark ? 0.72 : 0.68) : 0.14,
    aFire   : focus === 'all' || focus === 'fire' ? 1 : 0.16,
    aUp     : focus === 'all' || focus === 'updraft' ? 1 : 0.2,
    bg      : dark ? '#141418' : '#f8f7f5',
    ctrl    : dark ? '#6f8ad0' : '#405aa0',
    dark,
    focus,
    fx      : Math.max(42, Math.min(w - 96, sx(frontX))),
    groundY : h - 24,
    h,
    ink     : dark ? '#f2f1ee' : '#17171b',
    mono    : `500 9px ${fontStack(source.faces.mono)}`,
    mute    : dark ? '#a6a5a4' : '#5b5b5e',
    rule    : dark ? '#2d2d33' : '#d8d6d2',
    sx,
    vir     : dark ? '#43a67d' : '#1e9167',
    virHi   : dark ? '#65c99f' : '#116d4c',
    w,
    warm    : dark ? '#c38243' : '#995500'
  }
}

/**
 * Projects one fire-escape drone onto the elevation canvas.
 */
function firePoint(drone: DroneSnap, pc: PaintContext): { x: number, y: number } {
  const climb = Math.max(0, (drone.x - 160) / 170) * 56 + (drone.state === 2 ? 14 : drone.state === 3 ? 20 : 0)
  const y     = pc.groundY - 72 - climb + drone.y * 0.66
  return { x: pc.sx(drone.x), y: Math.max(28, Math.min(pc.groundY - 18, y)) }
}

/**
 * Draws the background fill, altitude hairlines, and ground horizon.
 */
function drawBackdrop(ctx: CanvasRenderingContext2D, pc: PaintContext): void {
  const { bg, dark, groundY, h, mono, mute, rule, w } = pc
  ctx.fillStyle = bg
  ctx.fillRect(0, 0, w, h)
  ctx.strokeStyle = rule
  ctx.lineWidth   = 0.8
  ctx.font        = mono
  for (const [altM, frac] of [[40, 0.72], [80, 0.44], [120, 0.16]] as const) {
    const y         = frac * groundY
    ctx.globalAlpha = dark ? 0.45 : 0.6
    ctx.beginPath()
    ctx.moveTo(40, y)
    ctx.lineTo(w - 12, y)
    ctx.stroke()
    ctx.globalAlpha = 1
    ctx.fillStyle   = mute
    ctx.fillText(`${altM}M`, 8, y + 3)
  }
  ctx.strokeStyle = rule
  ctx.lineWidth   = 1.2
  ctx.beginPath()
  ctx.moveTo(8, groundY)
  ctx.lineTo(w - 10, groundY)
  ctx.stroke()
}

/**
 * Draws the left-edge architectural updraft contour arches and glide corridor.
 */
function drawUpdrafts(ctx: CanvasRenderingContext2D, pc: PaintContext): void {
  const { aFire, aUp, dark, focus, fx, groundY, mono, vir, w, warm } = pc
  const arches = [
    { alpha: (dark ? 0.06 : 0.05) * aUp, rx: fx * 0.98, ry: groundY * 0.72 },
    { alpha: (dark ? 0.08 : 0.065) * aUp, rx: fx * 0.68, ry: groundY * 0.52 },
    { alpha: (dark ? 0.1 : 0.08) * aUp, rx: fx * 0.38, ry: groundY * 0.31 }
  ]
  for (const arch of arches) {
    ctx.save()
    ctx.beginPath()
    ctx.rect(0, 0, w, groundY)
    ctx.clip()
    ctx.fillStyle = dark ? `rgba(195, 130, 67, ${arch.alpha})` : `rgba(153, 85, 0, ${arch.alpha})`
    ctx.beginPath()
    ctx.ellipse(8, groundY, Math.max(18, arch.rx), arch.ry, 0, Math.PI, Math.PI * 2)
    ctx.fill()
    ctx.strokeStyle = warm
    ctx.globalAlpha = (dark ? 0.5 : 0.42) * aUp
    ctx.lineWidth   = focus === 'updraft' ? 1.5 : 1
    ctx.setLineDash([4, 4])
    ctx.beginPath()
    ctx.ellipse(8, groundY, Math.max(18, arch.rx), arch.ry, 0, Math.PI * 1.5, Math.PI * 2)
    ctx.stroke()
    ctx.setLineDash([])
    ctx.restore()
  }
  ctx.fillStyle   = warm
  ctx.globalAlpha = 0.9 * aUp
  ctx.font        = mono
  if (fx > 50) ctx.fillText('+2K RIM', Math.max(44, fx - 44), 18)

  ctx.strokeStyle = vir
  ctx.globalAlpha = (dark ? 0.16 : 0.14) * aFire
  ctx.lineWidth   = 1
  for (const offset of [-18, 0, 18]) {
    ctx.beginPath()
    ctx.moveTo(fx + 14, groundY - 70 + offset)
    ctx.bezierCurveTo(fx + (w - fx) * 0.32, groundY - 86 + offset, fx + (w - fx) * 0.62, groundY - 138 + offset, w - 18, groundY - 164 + offset)
    ctx.stroke()
  }
  ctx.globalAlpha = 1
}

/**
 * Draws the thermal-only control flock as curved M-wing outlines and active
 * 7-neighbor Viridian relay chords.
 */
function drawControlAndEdges(ctx: CanvasRenderingContext2D, frame: WaveFrame, pc: PaintContext): void {
  const { aCtrl, aFire, ctrl, dark, groundY, sx, vir, w } = pc
  const size      = w < 480 ? 6.2 : 7.6
  ctx.strokeStyle = ctrl
  ctx.lineWidth   = w < 480 ? 1.45 : 1.65
  ctx.globalAlpha = aCtrl
  ctx.lineCap     = 'round'
  ctx.lineJoin    = 'round'
  for (let index = 0; index < frame.drones.length; index += 2) {
    const drone = frame.drones[index]!
    const x     = sx(drone.cx)
    const y     = Math.max(36, Math.min(groundY - 14, groundY - 52 + drone.cy * 0.6))
    ctx.save()
    ctx.translate(x, y)
    ctx.rotate(Math.atan2(drone.cvy, drone.cvx) * 0.36)
    ctx.beginPath()
    ctx.moveTo(-size * 1.15, size * 0.34)
    ctx.bezierCurveTo(-size * 0.75, -size * 0.62, -size * 0.22, -size * 0.56, 0, size * 0.14)
    ctx.bezierCurveTo(size * 0.26, -size * 0.56, size * 0.78, -size * 0.66, size * 1.18, -size * 0.08)
    ctx.stroke()
    ctx.restore()
  }
  if (frame.edges.length > 0) {
    ctx.strokeStyle = vir
    ctx.globalAlpha = (dark ? 0.34 : 0.28) * aFire
    ctx.lineWidth   = 0.9
    ctx.beginPath()
    for (const [a, b] of frame.edges) {
      const pa = firePoint(frame.drones[a]!, pc)
      const pb = firePoint(frame.drones[b]!, pc)
      ctx.moveTo(pa.x, pa.y)
      ctx.lineTo(pb.x, pb.y)
    }
    ctx.stroke()
  }
  ctx.globalAlpha = 1
}

/**
 * Draws Thermur's traced starling silhouettes and ground distance ticks.
 */
function drawFireBirdsAndTicks(ctx: CanvasRenderingContext2D, frame: WaveFrame, pc: PaintContext): void {
  const { aFire, groundY, ink, mono, mute, rule, sx, vir, virHi, w } = pc
  const glyphs  = wideGlyphs()
  const birdLen = w < 480 ? 11.5 : 14.5
  const step    = w < 480 ? 2 : 1
  for (let index = 0; index < frame.drones.length; index += step) {
    if (w >= 480 && index % 3 === 1) continue
    const drone = frame.drones[index]!
    const point = firePoint(drone, pc)
    const pitch = drone.state === 2 ? -0.34 : drone.state === 3 ? -0.22 : -0.1
    const len   = birdLen * (drone.state === 2 ? 1.12 : 0.94)
    ctx.save()
    ctx.globalAlpha = aFire
    if (drone.state === 2) {
      ctx.strokeStyle = vir
      ctx.globalAlpha = 0.42 * aFire
      ctx.lineWidth   = 1
      ctx.beginPath()
      ctx.moveTo(point.x - len * 0.85, point.y + 3)
      ctx.lineTo(point.x - len * 1.55, point.y + 8)
      ctx.stroke()
      ctx.globalAlpha = aFire
    }
    ctx.translate(point.x, point.y)
    ctx.rotate(pitch)
    ctx.scale(len, len)
    ctx.fillStyle = drone.state === 2 ? virHi : drone.state === 1 ? vir : drone.state === 3 ? mute : ink
    ctx.fill(glyphs[index % glyphs.length]!)
    ctx.restore()
  }
  ctx.fillStyle = mute
  ctx.font      = mono
  for (const meters of [100, 200, 300]) {
    const x = sx(meters)
    if (x > 46 && x < w - 30) {
      ctx.strokeStyle = rule
      ctx.lineWidth   = 1
      ctx.beginPath()
      ctx.moveTo(x, groundY)
      ctx.lineTo(x, groundY + 4)
      ctx.stroke()
      ctx.fillText(`${meters}M`, x - 11, groundY + 15)
    }
  }
}

/**
 * Paints one frame of the side-elevation soaring cross-section onto `canvas`.
 */
export function drawEscapeCanvas(
  canvas : HTMLCanvasElement,
  frame  : WaveFrame,
  dark   : boolean,
  focus  : LayerFocus
): void {
  const rect = canvas.getBoundingClientRect()
  if (rect.width <= 0 || rect.height <= 0) return

  const dpr = Math.min(2, window.devicePixelRatio || 1)
  const pw  = Math.round(rect.width * dpr)
  const ph  = Math.round(rect.height * dpr)
  if (canvas.width !== pw || canvas.height !== ph) {
    canvas.width  = pw
    canvas.height = ph
  }
  const ctx = canvas.getContext('2d')
  if (ctx === null) return

  ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
  const pc = buildContext(rect.width, rect.height, frame.frontX, dark, focus)
  drawBackdrop(ctx, pc)
  drawUpdrafts(ctx, pc)
  drawControlAndEdges(ctx, frame, pc)
  drawFireBirdsAndTicks(ctx, frame, pc)
}
