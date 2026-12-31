import type { Tones } from '../canvas/tones.ts'
import * as common from '../common.ts'
import type { Scheme } from '../identity.ts'
import { type Column, drafted } from './drafts.ts'
import { type Paints, paintsOf } from './paints.ts'
import type { Plane } from './plane.ts'
import { type Tongue, tonguesOf } from './tongues.ts'

interface Mote {
  drift: number
  offset: number
  smoke: boolean
  span: number
}

/**
 * The shape the Lookout draws its plume in: its height and its breadth in
 * meters, and the degrees its crest leans east of the hearth.
 */
export interface Plume {
  breadth_m: number
  height_m: number
  lean_deg: number
}

/**
 * The plume a set fire is drawn as.
 */
export const PLUME: Plume = { breadth_m: 442, height_m: 935, lean_deg: 10 }

const LICKS = 6
const MOTES = 72
const STATIONS = 13

/**
 * The flame drawn over a set fire's hearth, its shape taken from `Plume` alone.
 * It is a picture of a fire: it holds no temperature or wind, and no drone
 * reads it.
 */
export class Blaze {
  readonly #column: Column = { center: rise => this.#center(rise), width: rise => this.#width(rise) }
  readonly #edges = new Float64Array((STATIONS + 1) * 3)
  readonly #licks: readonly Mote[]
  readonly #motes: readonly Mote[]
  readonly #paints = new Map<Scheme, Paints>()
  readonly #tones: Tones
  readonly #tongues: readonly Tongue[]
  #half = 0
  #high = 0
  #ox = 0
  #oy = 0
  #slope = 0
  #strength = 0
  #t = 0

  constructor(tones: Tones, seed = 0) {
    const random = common.mulberry(seed)
    const mote = (): Mote => ({
      drift: random() * 2 - 1,
      offset: random(),
      smoke: random() < 0.34,
      span: 1.4 + random() * 2.1
    })
    this.#tones = tones
    this.#licks = Array.from({ length: LICKS }, mote)
    this.#motes = Array.from({ length: MOTES }, mote)
    this.#tongues = tonguesOf(random)
  }

  /**
   * The plume's middle, in pixels across, `rise` pixels above the hearth.
   */
  #center(rise: number): number {
    const u = rise / this.#high
    const bend = this.#slope * rise * (0.55 + 0.55 * Math.min(1.15, u))
    const sway =
      0.16 * Math.sin(u * 7.5 - this.#t * 2.35) * Math.min(1, u * 1.6) +
      0.08 * Math.sin(u * 14.3 - this.#t * 3.85 + 1.3) * u
    return this.#ox + bend + sway * this.#half
  }

  /**
   * The plume's half-width in pixels `rise` pixels above the hearth, the
   * breadth's half at 0.58 of its height.
   */
  #width(rise: number): number {
    const u = Math.min(1.25, rise / this.#high)
    const bulge = (1 + 0.18 * Math.sin(Math.PI * Math.min(1, u * 1.1))) / 1.163
    return this.#half * (0.35 + 1.12 * u) * bulge
  }

  /**
   * Fills an ellipse `rx` by `ry` about `x` and `y` with a unit `gradient`.
   */
  #blot(ctx: CanvasRenderingContext2D, gradient: CanvasGradient, x: number, y: number, rx: number, ry: number): void {
    ctx.save()
    ctx.translate(x, y)
    ctx.scale(rx, ry)
    ctx.fillStyle = gradient
    ctx.beginPath()
    ctx.arc(0, 0, 1, 0, Math.PI * 2)
    ctx.fill()
    ctx.restore()
  }

  /**
   * Writes the two sides and the height of `tongue`, standing `reach` pixels
   * tall, at each station from its foot to its tip.
   */
  #edge(tongue: Tongue, reach: number): void {
    const { curl, offset, phase, rate, width } = tongue
    const t = this.#t
    const base = this.#width(0)
    const edges = this.#edges
    for (let k = 0; k <= STATIONS; k++) {
      const s = k / STATIONS
      const rise = s * reach
      const envelope = this.#width(rise)
      const eddy = Math.sin(s * 6.8 - t * rate + phase) * envelope * 0.16 * Math.sin(Math.PI * Math.min(1, s * 0.92))
      const x =
        this.#center(rise) +
        offset * (base * (1 - 0.25 * s) + (envelope - base) * 0.46 * s) +
        eddy +
        curl * envelope * 0.18 * s * s
      const belly = (1 - s) ** 0.72 * (0.48 + 0.72 * Math.sin(Math.PI * s ** 0.52))
      const ripple = 1 + 0.16 * Math.sin(s * 9.5 - t * rate * 1.15 + phase) * s
      const half = Math.max(0.8, envelope * width * belly * ripple)
      edges[k * 3] = x - half
      edges[k * 3 + 1] = x + half
      edges[k * 3 + 2] = this.#oy - rise
    }
  }

  #tongue(ctx: CanvasRenderingContext2D, tongue: Tongue, gradient: CanvasGradient): void {
    const { phase, rate } = tongue
    const t = this.#t
    const breath = 1 + 0.075 * Math.sin(t * rate + phase) + 0.045 * Math.sin(t * rate * 1.7 + phase * 2.1)
    const reach = this.#high * tongue.reach * breath
    const edges = this.#edges
    this.#edge(tongue, reach)
    const top = STATIONS * 3
    ctx.beginPath()
    ctx.moveTo(edges[0]!, edges[2]!)
    for (let k = 1; k < STATIONS; k++) {
      const at = k * 3
      ctx.quadraticCurveTo(
        edges[at]!,
        edges[at + 2]!,
        (edges[at]! + edges[at + 3]!) / 2,
        (edges[at + 2]! + edges[at + 5]!) / 2
      )
    }
    ctx.quadraticCurveTo((edges[top]! + edges[top + 1]!) / 2, edges[top + 2]! - 3, edges[top - 2]!, edges[top - 1]!)
    for (let k = STATIONS - 1; k > 0; k--) {
      const at = k * 3
      ctx.quadraticCurveTo(
        edges[at + 1]!,
        edges[at + 2]!,
        (edges[at + 1]! + edges[at - 2]!) / 2,
        (edges[at + 2]! + edges[at - 1]!) / 2
      )
    }
    ctx.closePath()
    ctx.save()
    ctx.translate(this.#ox, this.#oy)
    ctx.scale(1, reach)
    ctx.fillStyle = gradient
    ctx.fill()
    ctx.restore()
  }

  #smoke(ctx: CanvasRenderingContext2D, puff: CanvasGradient): void {
    for (let i = 0; i < 9; i++) {
      const cycle = (this.#t * (0.28 + (i % 3) * 0.06) + i * 0.37) % 1
      const rise = (0.48 + cycle * 0.62) * this.#high
      const wide = this.#width(rise)
      const x = this.#center(rise) + ((i % 2) * 2 - 1) * (0.25 + 0.45 * cycle) * wide
      const radius = Math.max(4, wide * (0.34 + 0.45 * cycle))
      ctx.globalAlpha = 0.18 * Math.sin(Math.PI * cycle) * this.#strength
      this.#blot(ctx, puff, x, this.#oy - rise, radius, radius)
    }
  }

  #flecks(ctx: CanvasRenderingContext2D, gradient: CanvasGradient): void {
    for (const { drift, offset, span } of this.#licks) {
      const cycle = (this.#t / span + offset) % 1
      const rise = (0.58 + cycle * 0.44) * this.#high
      const wide = this.#width(rise)
      const rx = Math.max(1.5, wide * 0.1 * (1 - 0.55 * cycle))
      ctx.save()
      ctx.globalAlpha = Math.sin(Math.PI * cycle) * this.#strength
      ctx.translate(this.#center(rise) + drift * wide * (0.38 + 0.32 * cycle), this.#oy - rise)
      ctx.rotate(Math.atan(this.#slope) * 0.72 + Math.sin(this.#t * 4.2 + offset * 7) * 0.22)
      ctx.scale(rx, rx * (2.1 + 0.65 * (1 - cycle)))
      ctx.translate(0, 0.8)
      ctx.scale(1, 1.8)
      ctx.fillStyle = gradient
      ctx.beginPath()
      ctx.moveTo(0, -1)
      ctx.bezierCurveTo(0.95, -0.55, 0.8, -0.08, 0, 0)
      ctx.bezierCurveTo(-0.8, -0.08, -0.95, -0.55, 0, -1)
      ctx.fill()
      ctx.restore()
    }
  }

  #shells(ctx: CanvasRenderingContext2D, color: string): void {
    ctx.strokeStyle = color
    ctx.lineWidth = 1
    ctx.setLineDash([4, 5])
    for (let shell = 0; shell < 2; shell++) {
      const rise = this.#high * (shell ? 0.96 : 0.65)
      ctx.globalAlpha = (shell ? 0.2 : 0.32) * this.#strength
      ctx.beginPath()
      ctx.ellipse(
        this.#center(rise * 0.55),
        this.#oy - rise * 0.52,
        this.#width(rise * 0.55) * (shell ? 1.28 : 0.95),
        rise * 0.56,
        Math.atan(this.#slope) * 0.55,
        Math.PI * 0.95,
        Math.PI * 2.05
      )
      ctx.stroke()
    }
  }

  #sparks(ctx: CanvasRenderingContext2D, { puff, sparks }: Paints): void {
    for (let i = 0; i < this.#motes.length; i++) {
      const { drift, offset, smoke, span } = this.#motes[i]!
      const u = (this.#t / span + offset) % 1
      const rise = u * (smoke ? 1.2 : 1.05) * this.#high
      const x = this.#center(rise) + drift * this.#width(rise) * 0.7 + Math.sin(u * 8 + i) * 6 * u
      if (smoke) {
        const radius = this.#half * (0.12 + 0.34 * u)
        ctx.globalAlpha = 0.15 * (1 - u) * this.#strength
        this.#blot(ctx, puff, x, this.#oy - rise, radius, radius)
        continue
      }
      ctx.globalAlpha = 0.92 * (1 - u * 0.85) * this.#strength
      ctx.fillStyle = sparks[i % sparks.length]!
      ctx.beginPath()
      ctx.arc(x, this.#oy - rise, u < 0.35 ? 1.6 : 1.15, 0, Math.PI * 2)
      ctx.fill()
    }
  }

  /**
   * Paints the plume `plume` shapes over the hearth of `plane`, at `strength`
   * of full from none to one, the updraft arrows over it where `drafts`
   * holds.
   */
  paint(
    ctx: CanvasRenderingContext2D,
    plane: Plane,
    plume: Plume,
    scheme: Scheme,
    strength: number,
    drafts = false
  ): void {
    if (strength <= 0 || plane.scale <= 0) return
    this.#ox = plane.ox
    this.#oy = plane.oy
    this.#high = plume.height_m * plane.scale
    this.#half = (plume.breadth_m * plane.scale) / 2
    this.#slope = Math.tan((plume.lean_deg * Math.PI) / 180)
    this.#strength = strength
    const paints = common.cached(this.#paints, scheme, () => paintsOf(ctx, scheme, this.#tones))
    const crest = this.#high * 0.45
    ctx.save()
    ctx.globalAlpha = strength
    this.#blot(ctx, paints.glow, this.#center(crest), this.#oy - crest, this.#half * 2.1, this.#high * 0.72)
    this.#smoke(ctx, paints.puff)
    ctx.globalAlpha = strength
    for (const tongue of this.#tongues) this.#tongue(ctx, tongue, paints.tongues[tongue.layer]!)
    this.#flecks(ctx, paints.licks)
    this.#shells(ctx, paints.contour)
    this.#sparks(ctx, paints)
    if (drafts) {
      ctx.strokeStyle = ctx.fillStyle = paints.contour
      ctx.globalAlpha = (scheme === 'dark' ? 0.54 : 0.56) * strength
      drafted(ctx, this.#column, this.#oy, this.#high, this.#slope)
    }
    ctx.globalAlpha = strength
    this.#blot(ctx, paints.bed, this.#ox, this.#oy, Math.max(14, this.#width(0)), 4.4)
    ctx.restore()
  }

  /**
   * Moves the flame's motion on by `dt` seconds.
   */
  step(dt: number): void {
    this.#t += dt
  }
}
