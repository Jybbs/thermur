import type { Tones } from '../canvas/tones.ts'
import * as common from '../common.ts'
import type { Scheme } from '../identity.ts'
import { type Column, type View, breadthAt } from './crest.ts'
import { type Updraft, drafted, shelled, spined } from './drafts.ts'
import { Haze } from './haze.ts'
import { hearthed } from './hearth.ts'
import { Motes, curled } from './motes.ts'
import { type Paints, LIFT, paintsOf } from './paints.ts'
import { type Lick, type Tongue, licked, licksOf, tonguesOf } from './tongues.ts'

/**
 * How the flame is drawn: the seconds its clock stands at when a flight
 * starts, the seed its tongues, licks, and motes are drawn from, the stations
 * a tongue's sides are traced at, and in each scheme the opacity of its
 * updraft arrows, of a lick at its brightest, of its inner and outer shells,
 * of its smoke, and of the line up its middle.
 */
const FLAME = {
  clock: 5.8,
  seed: 109,
  shown: {
    dark: { arrows: 0.54, lick: 0.42, shells: [0.32, 0.18], smoke: 0.14, spine: 0.45 },
    light: { arrows: 0.56, lick: 0.46, shells: [0.3, 0.2], smoke: 0.16, spine: 0.5 }
  },
  stations: 13
} as const

/**
 * The flame drawn over a set fire's hearth, its shape taken from the plume's
 * column alone. It is a picture of a fire: it holds no temperature or wind,
 * and no drone reads it.
 */
export class Blaze {
  #burn = 0
  readonly #edges = new Float64Array((FLAME.stations + 1) * 3)
  readonly #flue: Updraft = {
    center: rise => this.#center(rise),
    high: 0,
    oy: 0,
    slope: 0,
    width: rise => breadthAt(this.#shape, rise)
  }
  readonly #haze: Haze
  readonly #licks: readonly Lick[]
  readonly #motes: Motes
  #ox = 0
  readonly #paints = new Map<Scheme, Paints>()
  #shape: Pick<Column, 'flare' | 'foot' | 'girth' | 'high'> = { flare: 0, foot: 0, girth: 0, high: 0 }
  #t: number = FLAME.clock
  readonly #tones: Tones
  readonly #tongues: readonly Tongue[]

  constructor(tones: Tones) {
    const random = common.mulberry(FLAME.seed)
    this.#tones = tones
    this.#tongues = tonguesOf(random)
    this.#licks = licksOf(random)
    this.#motes = new Motes(random)
    this.#haze = new Haze(tones)
  }

  /**
   * The plume's middle, in pixels across, `rise` pixels above the hearth: bent
   * by its lean more the higher it rises, and swaying on two waves that a
   * broader plume and a harder burn widen.
   */
  #center(rise: number): number {
    const { girth, high } = this.#shape
    const u = Math.min(1.2, rise / Math.max(36, high))
    const bend = this.#flue.slope * rise * (0.55 + 0.55 * Math.min(1.15, u))
    const sway =
      (4.5 + 7.5 * girth) * Math.sin(rise / 44 - this.#t * 2.35) * Math.min(1, u * 1.6) +
      (2.2 + 3.4 * girth) * Math.sin(rise / 23 - this.#t * 3.85 + 1.3) * u
    return this.#ox + bend + sway * Math.min(1.1, this.#burn)
  }

  /**
   * The share of full heat the haze shows at `x` pixels across and `y` down:
   * the hotter of the coals' glow about the hearth and the plume's, which
   * falls off from its middle and thins out past its crest.
   */
  readonly #heat = (x: number, y: number): number => {
    const { foot, girth, high } = this.#shape
    const { oy } = this.#flue
    const rise = Math.max(0, oy - y)
    const u = rise / Math.max(32, high)
    if (y > oy + 14 || u > 1.28) return 0
    const bed = Math.max(16, foot * 1.15)
    const off = ((x - this.#ox) ** 2 + (y - oy) ** 2 / 0.42) / (bed * bed)
    const wide = Math.max(12, this.#flue.width(rise))
    const core = Math.exp(-((x - this.#center(rise)) ** 2) / (2 * wide * wide))
    const thin = (1 - common.smoothstep(0.72, 1.24, u)) * Math.exp(-0.52 * u) * Math.sqrt(Math.max(14, foot) / wide)
    const plume = 44 * (0.72 + 0.36 * Math.min(1.5, girth)) * core * thin
    return Math.min(1, (this.#burn * Math.max(off < 8 ? 46 * Math.exp(-off * 0.6) : 0, plume)) / 32)
  }

  /**
   * Writes the two sides and the height of `tongue`, standing `reach` pixels
   * tall, at each station from its foot to its tip.
   */
  #edge(tongue: Tongue, reach: number): void {
    const { curl, offset, phase, rate, width } = tongue
    const t = this.#t
    const base = this.#shape.foot
    for (let k = 0; k <= FLAME.stations; k++) {
      const s = k / FLAME.stations
      const rise = s * reach
      const envelope = this.#flue.width(rise)
      const eddy =
        Math.sin(s * 6.8 - t * rate + phase) * (2.6 + envelope * 0.13) * Math.sin(Math.PI * Math.min(1, s * 0.92))
      const x =
        this.#center(rise) +
        offset * (base * (1 - 0.25 * s) + (envelope - base) * 0.46 * s) +
        eddy +
        curl * envelope * 0.18 * s * s
      const belly = (1 - s) ** 0.72 * (0.48 + 0.72 * Math.sin(Math.PI * s ** 0.52))
      const ripple = 1 + 0.16 * Math.sin(s * 9.5 - t * rate * 1.15 + phase) * s
      const half = Math.max(0.8, envelope * width * belly * ripple)
      this.#edges[k * 3] = x - half
      this.#edges[k * 3 + 1] = x + half
      this.#edges[k * 3 + 2] = this.#flue.oy - rise
    }
  }

  /**
   * Fills `tongue` with `gradient`, run from its root on the hearth to its tip.
   */
  #tongue(ctx: CanvasRenderingContext2D, tongue: Tongue, gradient: CanvasGradient): void {
    const { offset, phase, rate } = tongue
    const breath = 1 + 0.075 * Math.sin(this.#t * rate + phase) + 0.045 * Math.sin(this.#t * rate * 1.7 + phase * 2.1)
    const edges = this.#edges
    const top = FLAME.stations * 3
    this.#edge(tongue, Math.max(22, this.#shape.high * tongue.reach * breath))
    const tip = (edges[top]! + edges[top + 1]!) / 2
    ctx.beginPath()
    ctx.moveTo(edges[0]!, edges[2]!)
    for (let at = 3; at < top; at += 3) {
      ctx.quadraticCurveTo(
        edges[at]!,
        edges[at + 2]!,
        (edges[at]! + edges[at + 3]!) / 2,
        (edges[at + 2]! + edges[at + 5]!) / 2
      )
    }
    ctx.quadraticCurveTo(tip, edges[top + 2]! - 3, edges[top - 2]!, edges[top - 1]!)
    for (let at = top - 3; at > 0; at -= 3) {
      ctx.quadraticCurveTo(
        edges[at + 1]!,
        edges[at + 2]!,
        (edges[at + 1]! + edges[at - 2]!) / 2,
        (edges[at + 2]! + edges[at - 1]!) / 2
      )
    }
    ctx.closePath()
    const root = this.#ox + offset * this.#shape.foot * 0.5
    const long = Math.hypot(tip - root, edges[top + 2]! - this.#flue.oy)
    ctx.save()
    ctx.translate(root, this.#flue.oy)
    ctx.rotate(Math.atan2(tip - root, this.#flue.oy - edges[top + 2]!))
    ctx.scale(long, long)
    ctx.fillStyle = gradient
    ctx.fill()
    ctx.restore()
  }

  /**
   * Draws the flame of a fire burning at `#burn` of full in the scheme's
   * `paints`: the line up its middle, its haze, its smoke, its tongues from
   * the sheath in, its licks, its shells, its updraft arrows where `drafts`
   * holds, and its motes.
   */
  #flame(ctx: CanvasRenderingContext2D, paints: Paints, scheme: Scheme, drafts: boolean): void {
    const shown = FLAME.shown[scheme]
    const burnt = Math.min(1, this.#burn)
    ctx.strokeStyle = paints.lead
    ctx.globalAlpha = shown.spine
    spined(ctx, this.#flue, this.#ox)
    ctx.globalAlpha = 1
    this.#haze.paint(ctx, scheme, this.#heat)
    curled(ctx, paints.puff, this.#flue, this.#t, shown.smoke * burnt)
    ctx.globalAlpha = Math.min(LIFT, 0.78 + 0.24 * this.#burn) / LIFT
    for (const tongue of this.#tongues) this.#tongue(ctx, tongue, paints.tongues[tongue.layer]!)
    ctx.fillStyle = paints.licks
    for (const lick of this.#licks) licked(ctx, lick, this.#flue, this.#t, shown.lick * burnt)
    ctx.strokeStyle = ctx.fillStyle = paints.contour
    shelled(ctx, this.#flue, shown.shells)
    ctx.globalAlpha = shown.arrows
    if (drafts) drafted(ctx, this.#flue)
    this.#motes.paint(ctx, paints, scheme, this.#flue, burnt)
  }

  /**
   * Sizes the flame's haze to a drawing `w` pixels across and `h` down.
   */
  fit(g: { h: number; w: number }): void {
    this.#haze.fit(g.h, g.w)
  }

  /**
   * Paints the hearth of `view`, and over it the plume standing as `column`
   * while a fire is `lit`, the updraft arrows on it where `drafts` holds.
   */
  paint(ctx: CanvasRenderingContext2D, view: View, column: Column, scheme: Scheme, lit: boolean, drafts = false): void {
    if (view.scale <= 0) return
    const paints = common.cached(this.#paints, scheme, () => paintsOf(ctx, scheme, this.#tones))
    this.#ox = view.ox
    this.#shape = column
    this.#burn = lit ? column.burn : 0
    this.#flue.high = column.high
    this.#flue.oy = view.oy
    this.#flue.slope = column.slope
    ctx.save()
    if (lit) this.#flame(ctx, paints, scheme, drafts)
    ctx.globalAlpha = 1
    hearthed(ctx, paints, view.ox, view.oy, lit ? column.foot : undefined)
    ctx.restore()
  }

  /**
   * Sets the flame's clock back to where it stands when a flight starts.
   */
  restart(): void {
    this.#t = FLAME.clock
  }

  /**
   * Moves the flame's motion on by `dt` seconds of the flight, its motes only
   * while the fire burns.
   */
  step(dt: number): void {
    this.#t += dt
    if (this.#burn > 0) this.#motes.step(dt, this.#burn)
  }
}
