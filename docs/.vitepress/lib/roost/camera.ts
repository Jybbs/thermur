import type { Geometry } from '../canvas/part.ts'
import type { Tones } from '../canvas/tones.ts'
import { shadeOf } from '../identity.ts'
import * as common from '../common.ts'
import { ROOST } from './flight.ts'

/**
 * Circular roost disk radius in meters, default camera azimuth in radians,
 * and orbit angular speed in radians per second.
 */
export const RADIUS = 420
export const BASE_FACING = -Math.PI * 0.42
export const ORBIT_RATE = 0.14

/**
 * The four camera presets of the 3D roost view. Only `orbit` rotates
 * automatically, while `follow`, `horizon`, and `top` stay steady unless
 * dragged.
 */
export type CameraMode = 'follow' | 'horizon' | 'orbit' | 'top'

/**
 * Perspective camera framing the 3D roost scene.
 */
export interface Camera {
  across: number
  away: number
  down: number
  facing: number
  pitch: number
  scale: number
  x: number
  y: number
}

/**
 * Mutable camera state driven by preset selection, orbit rotation, and drag.
 */
export interface CameraRig {
  dragFacing: number
  dragPitch: number
  followX: number
  followY: number
  followZ: number
  mode: CameraMode
  orbit: number
}

function aimOrbit(c: Camera, rig: CameraRig, w: number, h: number): void {
  const padTop = w < 540 ? 94 : 54
  const padBottom = 60
  const basePitch = (33 * Math.PI) / 180
  const awayR = 3.8
  const yBotUnit = Math.sin(basePitch) * (awayR / (awayR - Math.cos(basePitch))) + 0.02
  const yTopUnit = -0.74
  const spanY = yBotUnit - yTopUnit
  const availH = Math.max(80, h - padTop - padBottom)
  const availW = Math.max(80, w - 36)
  const rScale = Math.min(availH / spanY, (availW * 0.5) / 1.1)
  const topY = padTop + (availH - spanY * rScale) / 2
  c.x = ROOST.east
  c.y = ROOST.north
  c.facing = rig.orbit + rig.dragFacing
  c.pitch = common.clamp(basePitch + rig.dragPitch, 0.14, 1.48)
  c.scale = rScale / RADIUS
  c.away = awayR * RADIUS
  c.across = w / 2
  c.down = topY - yTopUnit * rScale
}

/**
 * Aims `camera` for the active preset on a canvas `w` by `h` pixels. Only the
 * `orbit` preset tracks `rig.orbit`, while `follow`, `horizon`, and `top` stay
 * fixed at their base azimuth plus any interactive drag. `follow` zooms out far
 * enough to hold the ground under the followed point in frame.
 */
export function aimCamera(c: Camera, rig: CameraRig, w: number, h: number): void {
  if (rig.mode === 'follow') {
    c.x = rig.followX
    c.y = rig.followY
    c.facing = -Math.PI / 2 + rig.dragFacing
    c.pitch = common.clamp((38 * Math.PI) / 180 + rig.dragPitch, 0.14, 1.48)
    const span = Math.min(w * 0.48, h * 0.85)
    // Pixels from the drone down to just above the camera presets
    const room = Math.max(40, h * 0.48 - 56)
    const height = Math.max(rig.followZ, ROOST.height)
    const half = Math.max(175, height * (Math.sin(c.pitch) / 4 + (span * Math.cos(c.pitch)) / room))
    c.scale = span / half
    c.away = 4 * half
    c.across = w / 2
    const near = c.away / Math.max(c.away - rig.followZ * Math.sin(c.pitch), c.away * 0.12)
    c.down = h * 0.52 + rig.followZ * Math.cos(c.pitch) * near * c.scale
    return
  }
  if (rig.mode === 'horizon') {
    c.x = ROOST.east
    c.y = ROOST.north
    c.facing = BASE_FACING + rig.dragFacing
    c.pitch = common.clamp((16 * Math.PI) / 180 + rig.dragPitch, 0.08, 1.4)
    c.scale = Math.min(w * 0.44, h * 0.72) / RADIUS
    c.away = 3 * RADIUS
    c.across = w / 2
    c.down = h * 0.66
    return
  }
  if (rig.mode === 'top') {
    c.x = ROOST.east
    c.y = ROOST.north
    c.facing = -Math.PI / 2 + rig.dragFacing
    c.pitch = common.clamp((82 * Math.PI) / 180 + rig.dragPitch, 0.25, 1.54)
    c.scale = Math.min(w * 0.44, h * 0.44) / RADIUS
    c.away = 6 * RADIUS
    c.across = w / 2
    c.down = h * 0.52
    return
  }
  aimOrbit(c, rig, w, h)
}

/**
 * Projects a 3D world point `(x, y, z)` in meters through `camera` into `out`
 * as `[screenX, screenY, pxPerMeter]`.
 */
export function projectPoint(c: Camera, x: number, y: number, z: number, out: Float32Array): void {
  const dx = x - c.x
  const dy = y - c.y
  const right = dx * Math.cos(c.facing) - dy * Math.sin(c.facing)
  const ahead = dx * Math.sin(c.facing) + dy * Math.cos(c.facing)
  const depth = ahead * Math.cos(c.pitch) - z * Math.sin(c.pitch)
  const up = ahead * Math.sin(c.pitch) + z * Math.cos(c.pitch)
  const near = c.away / Math.max(c.away + depth, c.away * 0.12)
  out[0] = c.across + right * near * c.scale
  out[1] = c.down - up * near * c.scale
  out[2] = near * c.scale
}

/**
 * Traces a horizontal circle of `radius` meters at altitude `z` around the
 * roost center into `ctx`'s current path.
 */
function traceCircle(
  ctx: CanvasRenderingContext2D,
  camera: Camera,
  radius: number,
  z: number,
  out: Float32Array
): void {
  const segments = 100
  ctx.beginPath()
  for (let k = 0; k <= segments; k++) {
    const turn = (k / segments) * Math.PI * 2
    projectPoint(camera, ROOST.east + radius * Math.cos(turn), ROOST.north + radius * Math.sin(turn), z, out)
    if (k === 0) ctx.moveTo(out[0]!, out[1]!)
    else ctx.lineTo(out[0]!, out[1]!)
  }
}

const mono = (): string =>
  getComputedStyle(document.documentElement).getPropertyValue('--vp-font-family-mono').trim() || 'monospace'

/** Draws the disk, altitude guide, and north marker in the current projection. */
export function paintGround(
  ctx: CanvasRenderingContext2D,
  g: Geometry,
  camera: Camera,
  out: Float32Array,
  tones: Tones
): void {
  const ink = tones.ink(g.scheme, 1)
  const lead = shadeOf('lead', g.scheme)
  traceCircle(ctx, camera, RADIUS, 0, out)
  ctx.fillStyle = common.mix(shadeOf('ground', g.scheme), shadeOf('ink', g.scheme), g.scheme === 'dark' ? 0.055 : 0.045)
  ctx.fill()
  ctx.strokeStyle = lead
  ctx.globalAlpha = 0.72
  ctx.lineWidth = 1.6
  ctx.stroke()

  paintGrid(ctx, camera, out, ink)

  ctx.save()
  traceCircle(ctx, camera, RADIUS * 0.78, ROOST.height, out)
  ctx.strokeStyle = lead
  ctx.globalAlpha = 0.36
  ctx.setLineDash([4, 5])
  ctx.lineWidth = 1.1
  ctx.stroke()
  ctx.restore()

  projectPoint(camera, ROOST.east, ROOST.north + RADIUS + 28, 0, out)
  ctx.globalAlpha = 0.72
  ctx.fillStyle = ink
  ctx.font = `500 10px ${mono()}`
  ctx.textAlign = 'center'
  ctx.fillText('N', out[0]!, out[1]! + 3)
  ctx.globalAlpha = 1
}

function paintGrid(ctx: CanvasRenderingContext2D, camera: Camera, out: Float32Array, ink: string): void {
  ctx.strokeStyle = ink
  ctx.globalAlpha = 0.12
  ctx.lineWidth = 1
  ctx.beginPath()
  for (let off = -RADIUS + 60; off < RADIUS; off += 60) {
    const half = Math.sqrt(RADIUS * RADIUS - off * off)
    projectPoint(camera, ROOST.east + off, ROOST.north - half, 0, out)
    ctx.moveTo(out[0]!, out[1]!)
    projectPoint(camera, ROOST.east + off, ROOST.north + half, 0, out)
    ctx.lineTo(out[0]!, out[1]!)
    projectPoint(camera, ROOST.east - half, ROOST.north + off, 0, out)
    ctx.moveTo(out[0]!, out[1]!)
    projectPoint(camera, ROOST.east + half, ROOST.north + off, 0, out)
    ctx.lineTo(out[0]!, out[1]!)
  }
  ctx.stroke()
}
