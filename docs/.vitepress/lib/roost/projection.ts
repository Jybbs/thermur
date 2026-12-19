import { Marks }               from '../canvas/marks.ts'
import type { Geometry, Part } from '../canvas/part.ts'
import { Tones }               from '../canvas/tones.ts'
import * as common             from '../common.ts'
import { MURMUR }              from '../front/drawing.ts'
import { FLIGHT, Flock }       from '../front/flock.ts'
import { shadeOf }             from '../identity.ts'
import { BASE_FACING, type Camera, type CameraMode, type CameraRig, ORBIT_RATE, RADIUS, aimCamera, projectPoint, traceCircle } from './camera.ts'
import { EVERY, ROOST, type Reading, headings, height, spacing } from './flight.ts'

const COLD      = { heat: () => 0 }
const TRAIL_LEN = 36
const FADES     = [0.05, 0.09, 0.14, 0.2, 0.28, 0.38] as const
const LED       = 12
const PRE_STEPS = 18

/**
 * Live flight and camera telemetry emitted by `Roost3DPart`.
 */
export interface Roost3DReading extends Reading {
  facing    : number
  ledHeight : number
  pitch     : number
}

const mono = (): string =>
  getComputedStyle(document.documentElement).getPropertyValue('--vp-font-family-mono').trim() || 'monospace'

/**
 * 3D perspective roost canvas part: projects the composite's live 3D flock
 * over the gridded circular roost disk with a 150 m altitude guide ring,
 * ground drop shadows and vertical stems, 6-band fading 3D trails, traced
 * starling glyphs, ringed leader, and interactive drag-to-orbit camera modes.
 */
export class Roost3DPart implements Part {
  #before          = new Float64Array(0)
  readonly #camera : Camera = { across: 0, away: 1400, down: 0, facing: BASE_FACING, pitch: 0.62, scale: 1, x: ROOST.east, y: ROOST.north }
  #flock!          : Flock
  readonly #from   = new Float32Array(3)
  readonly #marks  : Marks
  readonly #out    = new Float32Array(3)
  readonly #read   : (reading: Roost3DReading) => void
  readonly #rig    : CameraRig = { dragFacing: 0, dragPitch: 0, followX: ROOST.east, followY: ROOST.north, mode: 'orbit', orbit: BASE_FACING }
  #seconds         = 0
  #since           = 0
  readonly #tones  : Tones
  #trailCount      = 0
  #trailHead       = 0
  #trailTick       = 0
  readonly #trails : Float32Array

  constructor(read: (reading: Roost3DReading) => void, marks: Marks, tones: Tones) {
    this.#tones  = tones
    this.#marks  = marks
    this.#read   = read
    this.#trails = new Float32Array(TRAIL_LEN * MURMUR.count * 3)
    this.#initFlock()
  }

  /**
   * Current camera azimuth in radians.
   */
  get facing(): number { return this.#camera.facing }

  /**
   * Current camera elevation pitch in radians.
   */
  get pitch(): number { return this.#camera.pitch }

  /**
   * Switches camera preset and clears interactive drag offsets.
   */
  setMode(mode: CameraMode): void {
    this.#rig.mode       = mode
    this.#rig.dragFacing = 0
    this.#rig.dragPitch  = 0
  }

  /**
   * Applies an interactive drag delta in radians to camera azimuth and pitch.
   */
  drag(dfacing: number, dpitch: number): void {
    this.#rig.dragFacing += dfacing
    this.#rig.dragPitch   = common.clamp(this.#rig.dragPitch + dpitch, -0.5, 0.85)
  }

  #pushTrail(): void {
    const pos = this.#flock.positions
    const off = this.#trailHead * pos.length
    for (let i = 0; i < pos.length; i++) this.#trails[off + i] = pos[i]!
    this.#trailHead  = (this.#trailHead + 1) % TRAIL_LEN
    this.#trailCount = Math.min(TRAIL_LEN, this.#trailCount + 1)
  }

  #initFlock(): void {
    const span    = 2 * RADIUS / FLIGHT.reach
    const pxScale = ROOST.spacing / FLIGHT.spacing
    this.#flock   = new Flock({ ...FLIGHT, count: MURMUR.count, glyphs: this.#marks.count, spacing: FLIGHT.spacing })
    this.#flock.region({ x0: 0, x1: span / pxScale, y0: 0, y1: 2 })
    this.#before     = new Float64Array(MURMUR.count * 3)
    this.#seconds    = 0
    this.#since      = 0
    this.#trailHead  = 0
    this.#trailCount = 0
    this.#reading(false)
    for (let step = 0; step < PRE_STEPS; step++) {
      this.#flock.settle(EVERY, COLD)
      this.#seconds += EVERY
      this.#pushTrail()
      this.#reading(true)
    }
    const p           = this.#flock.positions
    this.#rig.followX = p[LED * 3]!
    this.#rig.followY = p[LED * 3 + 1]!
  }

  #reading(measured: boolean): void {
    const positions = this.#flock.positions
    const turned    = measured ? headings(positions, this.#before) : { polarization: null, spread: null }
    this.#read({
      ...height(positions),
      ...turned,
      facing    : this.#camera.facing,
      ledHeight : positions[LED * 3 + 2]!,
      pitch     : this.#camera.pitch,
      seconds   : this.#seconds,
      spacing   : spacing(positions)
    })
    this.#before.set(positions)
  }

  #paintSky(ctx: CanvasRenderingContext2D, g: Geometry): void {
    const sky     = this.#tones.sky(g.scheme)
    ctx.fillStyle = sky.top
    ctx.fillRect(0, 0, g.w, g.h)
    const count = sky.bands.length
    for (let k = 1; k < count; k++) {
      ctx.fillStyle = sky.bands[k]!
      ctx.fillRect(0, g.h * (k - 1 + 0.65) / count, g.w, g.h)
    }
  }

  #paintGround(ctx: CanvasRenderingContext2D, g: Geometry): void {
    const ink  = this.#tones.ink(g.scheme, 1)
    const lead = shadeOf('lead', g.scheme)
    traceCircle(ctx, this.#camera, RADIUS, 0, this.#out)
    ctx.fillStyle   = common.mix(shadeOf('ground', g.scheme), shadeOf('ink', g.scheme), g.scheme === 'dark' ? 0.055 : 0.045)
    ctx.fill()
    ctx.strokeStyle = lead
    ctx.globalAlpha = 0.72
    ctx.lineWidth   = 1.6
    ctx.stroke()

    ctx.strokeStyle = ink
    ctx.globalAlpha = 0.12
    ctx.lineWidth   = 1
    ctx.beginPath()
    for (let off = -RADIUS + 60; off < RADIUS; off += 60) {
      const half = Math.sqrt(RADIUS * RADIUS - off * off)
      projectPoint(this.#camera, ROOST.east + off, ROOST.north - half, 0, this.#out)
      ctx.moveTo(this.#out[0]!, this.#out[1]!)
      projectPoint(this.#camera, ROOST.east + off, ROOST.north + half, 0, this.#out)
      ctx.lineTo(this.#out[0]!, this.#out[1]!)
      projectPoint(this.#camera, ROOST.east - half, ROOST.north + off, 0, this.#out)
      ctx.moveTo(this.#out[0]!, this.#out[1]!)
      projectPoint(this.#camera, ROOST.east + half, ROOST.north + off, 0, this.#out)
      ctx.lineTo(this.#out[0]!, this.#out[1]!)
    }
    ctx.stroke()

    ctx.save()
    traceCircle(ctx, this.#camera, RADIUS * 0.78, ROOST.height, this.#out)
    ctx.strokeStyle = lead
    ctx.globalAlpha = 0.36
    ctx.setLineDash([4, 5])
    ctx.lineWidth   = 1.1
    ctx.stroke()
    ctx.restore()

    projectPoint(this.#camera, ROOST.east, ROOST.north + RADIUS + 28, 0, this.#out)
    ctx.globalAlpha = 0.72
    ctx.fillStyle   = ink
    ctx.font        = `500 10px ${mono()}`
    ctx.textAlign   = 'center'
    ctx.fillText('N', this.#out[0]!, this.#out[1]! + 3)
    ctx.globalAlpha = 1
  }

  #paintDrops(ctx: CanvasRenderingContext2D, g: Geometry): void {
    const pos       = this.#flock.positions
    ctx.fillStyle   = this.#tones.ink(g.scheme, 1)
    ctx.globalAlpha = 0.28
    for (let at = 0, i = 0; i < MURMUR.count; at += 3, i++) {
      projectPoint(this.#camera, pos[at]!, pos[at + 1]!, 0, this.#out)
      ctx.fillRect(this.#out[0]! - 0.9, this.#out[1]! - 0.9, 1.8, 1.8)
    }
    ctx.strokeStyle = this.#tones.ink(g.scheme, 0.24)
    ctx.lineWidth   = 1
    ctx.beginPath()
    for (let i = 0; i < MURMUR.count; i += 8) {
      const at = i * 3
      projectPoint(this.#camera, pos[at]!, pos[at + 1]!, 0, this.#out)
      ctx.moveTo(this.#out[0]!, this.#out[1]!)
      projectPoint(this.#camera, pos[at]!, pos[at + 1]!, pos[at + 2]!, this.#out)
      ctx.lineTo(this.#out[0]!, this.#out[1]!)
    }
    ctx.stroke()
    ctx.globalAlpha = 1
  }

  #paintTrails(ctx: CanvasRenderingContext2D, g: Geometry): void {
    const count     = MURMUR.count
    const part      = Math.max(1, Math.ceil(this.#trailCount / FADES.length))
    const start     = (this.#trailHead - this.#trailCount + TRAIL_LEN) % TRAIL_LEN
    ctx.strokeStyle = this.#tones.ink(g.scheme, 1)
    ctx.lineWidth   = 1
    ctx.lineJoin    = 'round'
    for (let fade = 0; fade < FADES.length; fade++) {
      const f0 = fade * part
      const f1 = Math.min(this.#trailCount - 1, (fade + 1) * part)
      if (f0 >= f1) continue
      ctx.globalAlpha = FADES[fade]!
      ctx.beginPath()
      for (let i = 0; i < count; i++) {
        for (let k = f0; k <= f1; k++) {
          const p = (((start + k) % TRAIL_LEN) * count + i) * 3
          projectPoint(this.#camera, this.#trails[p]!, this.#trails[p + 1]!, this.#trails[p + 2]!, this.#out)
          if (k === f0) ctx.moveTo(this.#out[0]!, this.#out[1]!)
          else ctx.lineTo(this.#out[0]!, this.#out[1]!)
        }
      }
      ctx.stroke()
    }
    ctx.globalAlpha = 1
  }

  #paintBirds(ctx: CanvasRenderingContext2D, g: Geometry, dpr: number): void {
    const pos      = this.#flock.positions
    const count    = MURMUR.count
    const prevSlot = (this.#trailHead - 2 + TRAIL_LEN) % TRAIL_LEN
    let ledX       = 0
    let ledY       = 0
    for (let i = 0; i < count; i++) {
      const at   = i * 3
      const prev = (prevSlot * count + i) * 3
      projectPoint(this.#camera, this.#trails[prev]!, this.#trails[prev + 1]!, this.#trails[prev + 2]!, this.#from)
      projectPoint(this.#camera, pos[at]!, pos[at + 1]!, pos[at + 2]!, this.#out)
      const angle  = Math.atan2(this.#out[1]! - this.#from[1]!, this.#out[0]! - this.#from[0]!)
      const length = common.clamp(12 * this.#out[2]!, 4.5, 16)
      const tone   = this.#tones.flock(g.scheme, common.clamp(pos[at + 2]! / (2 * ROOST.height), 0, 1), 0.94)
      if (i === LED) {
        ledX = this.#out[0]!
        ledY = this.#out[1]!
      }
      this.#marks.bird(ctx, dpr, this.#flock.glyph[i]!, this.#out[0]!, this.#out[1]!, angle, length, tone)
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.strokeStyle = this.#tones.ink(g.scheme, 0.92)
    ctx.lineWidth   = 1.5
    ctx.beginPath()
    ctx.arc(ledX, ledY, 15, 0, Math.PI * 2)
    ctx.stroke()
  }

  paint(ctx: CanvasRenderingContext2D, g: Geometry, dpr: number): void {
    aimCamera(this.#camera, this.#rig, g.w, g.h)
    this.#paintSky(ctx, g)
    this.#paintGround(ctx, g)
    this.#paintDrops(ctx, g)
    this.#paintTrails(ctx, g)
    this.#paintBirds(ctx, g, dpr)
  }

  step(dt: number): void {
    const flown = Math.min(dt, FLIGHT.stretch)
    this.#flock.step(flown, COLD)
    this.#seconds   += flown
    this.#since     += dt
    this.#trailTick += dt
    if (this.#rig.mode === 'orbit') this.#rig.orbit += dt * ORBIT_RATE
    const p    = this.#flock.positions
    const ease = 1 - Math.exp(-dt / 1.4)
    this.#rig.followX += (p[LED * 3]! - this.#rig.followX) * ease
    this.#rig.followY += (p[LED * 3 + 1]! - this.#rig.followY) * ease
    if (this.#trailTick >= 0.08) {
      this.#trailTick = 0
      this.#pushTrail()
    }
    if (this.#since < EVERY) return
    this.#since = 0
    this.#reading(true)
  }
}
