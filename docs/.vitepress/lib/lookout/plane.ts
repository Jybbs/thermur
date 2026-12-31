import type { Tones } from '../canvas/tones.ts'
import { type Scheme, shadeOf } from '../identity.ts'

interface Tick {
  at: number
  label: string
}

/**
 * The view the Lookout holds: the meters east and up it always shows, the
 * pixels under the ground line its labels stand in, the pixels kept clear
 * above the sky, the pixels either side of the hearth its name keeps clear of
 * meter labels, the fewest pixels between two grid lines, and the grid steps in
 * meters it picks from.
 */
const PLANE = {
  clear: 60,
  foot: 24,
  head: 8,
  high_m: 1300,
  room: 44,
  steps_m: [200, 500, 1000],
  wide_m: 2200
} as const

/**
 * The pixels drawn and skipped along a guide to a crest.
 */
const DASHES = [3, 4]
/**
 * The dash list of an unbroken line.
 */
const UNBROKEN: number[] = []

const lead = { dark: shadeOf('lead', 'dark'), light: shadeOf('lead', 'light') } as const

/**
 * The fixed side view of a drawing `w` by `h`: the hearth at the middle of its
 * ground line, at the pixels `ox` and `oy`, the whole of `PLANE.wide_m` by
 * `PLANE.high_m` inside it, and the pixels one meter spans, the same across
 * and up.
 */
export class Plane {
  readonly h: number
  readonly ox: number
  readonly oy: number
  readonly scale: number
  readonly w: number
  readonly #across: Tick[] = []
  readonly #gap: number
  readonly #up: Tick[] = []

  constructor(h: number, w: number) {
    const sky = Math.max(h - PLANE.foot - PLANE.head, 0)
    this.h = h
    this.w = w
    this.ox = w / 2
    this.oy = h - PLANE.foot
    this.scale = Math.min(w / PLANE.wide_m, sky / PLANE.high_m)
    const step = PLANE.steps_m.find(meters => meters * this.scale >= PLANE.room) ?? PLANE.steps_m.at(-1)!
    this.#gap = step * this.scale
    if (this.#gap <= 0) return
    for (let m = step; m * this.scale < this.ox - 30; m += step) {
      if (m * this.scale < PLANE.clear) continue
      this.#across.push({ at: this.ox - m * this.scale, label: `−${m}m` })
      this.#across.push({ at: this.ox + m * this.scale, label: `+${m}m` })
    }
    for (let m = step; this.oy - m * this.scale > 24; m += step) {
      this.#up.push({ at: this.oy - m * this.scale, label: `+${m}m` })
    }
  }

  #grid(ctx: CanvasRenderingContext2D): void {
    ctx.beginPath()
    for (let x = this.ox % this.#gap; x < this.w; x += this.#gap) {
      ctx.moveTo(x, 0)
      ctx.lineTo(x, this.oy)
    }
    for (let y = this.oy - this.#gap; y > 0; y -= this.#gap) {
      ctx.moveTo(0, y)
      ctx.lineTo(this.w, y)
    }
    ctx.stroke()
  }

  /**
   * Draws the hearth's cold bed and its name under the ground line.
   */
  #hearth(ctx: CanvasRenderingContext2D, scheme: Scheme, tones: Tones): void {
    ctx.fillStyle = tones.ink(scheme, 0.25)
    ctx.strokeStyle = lead[scheme]
    ctx.beginPath()
    ctx.ellipse(this.ox, this.oy, 12, 3.5, 0, 0, Math.PI * 2)
    ctx.fill()
    ctx.stroke()
    ctx.fillStyle = lead[scheme]
    ctx.textAlign = 'center'
    ctx.textBaseline = 'top'
    ctx.fillText('0,0 HEARTH', this.ox, this.oy + 6)
  }

  /**
   * Draws a dashed guide from the pixels `x` and `y` down to the ground line
   * and across to the vertical through the hearth, a dot where each lands, at
   * `strength` of full from none to one.
   */
  guide(ctx: CanvasRenderingContext2D, scheme: Scheme, strength: number, x: number, y: number): void {
    if (strength <= 0 || this.#gap <= 0) return
    const { ox, oy } = this
    ctx.save()
    ctx.strokeStyle = lead[scheme]
    ctx.fillStyle = lead[scheme]
    ctx.lineWidth = 1
    ctx.globalAlpha = 0.42 * strength
    ctx.setLineDash(DASHES)
    ctx.beginPath()
    ctx.moveTo(x, oy)
    ctx.lineTo(x, y)
    ctx.lineTo(ox, y)
    ctx.stroke()
    ctx.setLineDash(UNBROKEN)
    ctx.globalAlpha = 0.9 * strength
    ctx.beginPath()
    ctx.arc(x, oy, 2.5, 0, Math.PI * 2)
    ctx.moveTo(ox + 2.5, y)
    ctx.arc(ox, y, 2.5, 0, Math.PI * 2)
    ctx.fill()
    ctx.restore()
  }

  /**
   * Paints the plane beneath the flight: its grid, the ground line and the
   * vertical through the hearth, a tick and its meters at each grid line, the
   * names of the two axes, and the hearth's cold bed.
   */
  paint(ctx: CanvasRenderingContext2D, scheme: Scheme, tones: Tones): void {
    if (this.#gap <= 0) return
    const { h, ox, oy, w } = this
    ctx.save()
    ctx.fillStyle = tones.ink(scheme, 0.035)
    ctx.fillRect(0, oy, w, h - oy)
    ctx.lineWidth = 1
    ctx.strokeStyle = tones.ink(scheme, 0.06)
    this.#grid(ctx)

    ctx.strokeStyle = tones.ink(scheme, 0.28)
    ctx.beginPath()
    ctx.moveTo(0, oy)
    ctx.lineTo(w, oy)
    ctx.moveTo(ox, 0)
    ctx.lineTo(ox, oy)

    ctx.font = '500 10px "JetBrains Mono", ui-monospace, monospace'
    ctx.fillStyle = tones.ink(scheme, 0.6)
    ctx.textAlign = 'center'
    ctx.textBaseline = 'top'
    for (const { at, label } of this.#across) {
      ctx.moveTo(at, oy - 3.5)
      ctx.lineTo(at, oy + 3.5)
      ctx.fillText(label, at, oy + 6)
    }
    ctx.textAlign = 'left'
    ctx.textBaseline = 'middle'
    for (const { at, label } of this.#up) {
      ctx.moveTo(ox - 3.5, at)
      ctx.lineTo(ox + 3.5, at)
      ctx.fillText(label, ox + 6, at)
    }
    ctx.stroke()

    ctx.textAlign = 'right'
    ctx.textBaseline = 'bottom'
    ctx.fillText('WIDTH / LEAN +X', w - 10, oy - 6)
    ctx.textAlign = 'left'
    ctx.textBaseline = 'top'
    ctx.fillText('+Y HEIGHT', ox + 7, 10)
    this.#hearth(ctx, scheme, tones)
    ctx.restore()
  }
}
