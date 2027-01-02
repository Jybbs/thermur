import type { Scheme } from '../identity.ts'
import type { Updraft } from './drafts.ts'
import { type Paints, blot } from './paints.ts'

/**
 * How the motes rise: how many there are, the share of them that are smoke,
 * the seconds a mote lives at least and the most it gains on them, the share
 * of the flame's clock theirs runs at, the rate per second a spent mote rises
 * again at under a full burn, and the opacity a wisp of smoke starts at in
 * each scheme.
 */
const MOTES = {
  count: 104,
  life: [1.4, 2.1],
  pace: 0.45,
  rate: 24,
  smoke: 0.34,
  wisp: { dark: 0.13, light: 0.15 }
} as const

/**
 * Draws the nine curls of smoke that billow off the shoulders of `column` at
 * `t` seconds on the flame's clock, each filled with `puff` at `shown` of full
 * opacity where it is thickest.
 */
export function curled(
  ctx: CanvasRenderingContext2D,
  puff: CanvasGradient,
  column: Updraft,
  t: number,
  shown: number
): void {
  for (let i = 0; i < 9; i++) {
    const cycle = (t * (0.28 + (i % 3) * 0.06) + i * 0.37) % 1
    const rise = (0.48 + cycle * 0.72) * column.high
    const wide = column.width(rise)
    const aside = ((i % 2) * 2 - 1) * (0.25 + 0.45 * cycle) * wide + Math.sin(t * 1.4 + i) * 6
    ctx.globalAlpha = shown * Math.sin(Math.PI * cycle)
    blot(ctx, puff, column.center(rise) + aside, column.oy - rise, Math.max(12, wide * (0.34 + 0.45 * cycle)))
  }
}

/**
 * The sparks and the wisps of smoke that rise through a flame, each living its
 * span out and then rising again from the hearth. It holds one fixed set of
 * arrays and writes over them, so it never grows.
 */
export class Motes {
  readonly #drift = new Float32Array(MOTES.count)
  readonly #life = new Float32Array(MOTES.count)
  readonly #random: () => number
  readonly #smoke = new Uint8Array(MOTES.count)
  readonly #span = new Float32Array(MOTES.count)

  constructor(random: () => number) {
    this.#random = random
    for (let i = 0; i < MOTES.count; i++) {
      this.#rise(i)
      this.#life[i] = random() * this.#span[i]!
      this.#fill(i)
    }
  }

  /**
   * Draws whether mote `i` is smoke and how far off the plume's middle it
   * drifts.
   */
  #fill(i: number): void {
    this.#smoke[i] = Number(this.#random() < MOTES.smoke)
    this.#drift[i] = this.#random() * 2 - 1
  }

  /**
   * Starts mote `i` again at the hearth with a span of its own.
   */
  #rise(i: number): void {
    this.#life[i] = 0
    this.#span[i] = MOTES.life[0] + this.#random() * MOTES.life[1]
  }

  /**
   * Paints the motes up `column` in `scheme`, at `shown` of their full
   * opacity, a spark fading less over its rise than a wisp of smoke.
   */
  paint(ctx: CanvasRenderingContext2D, paints: Paints, scheme: Scheme, column: Updraft, shown: number): void {
    const reach = Math.max(48, column.high * 1.15)
    for (let i = 0; i < MOTES.count; i++) {
      const u = this.#life[i]! / this.#span[i]!
      if (u >= 1) continue
      const smoke = this.#smoke[i] === 1
      const rise = u * (smoke ? 1.05 : 0.92) * reach
      const x = column.center(rise) + this.#drift[i]! * column.width(rise) * 0.7 + Math.sin(u * 8 + i) * 6 * u
      if (smoke) {
        ctx.globalAlpha = MOTES.wisp[scheme] * (1 - u) * shown
        blot(ctx, paints.puff, x, column.oy - rise, 7 + 22 * u)
        continue
      }
      ctx.globalAlpha = 0.92 * (1 - u * 0.85) * shown
      ctx.fillStyle = paints.sparks[i % paints.sparks.length]!
      ctx.beginPath()
      ctx.arc(x, column.oy - rise, u < 0.35 ? 1.6 : 1.15, 0, Math.PI * 2)
      ctx.fill()
    }
  }

  /**
   * Moves the motes on by `dt` seconds of the flame's clock under a fire
   * burning at `burn` of full, a spent mote rising again at a chance that
   * grows with both.
   */
  step(dt: number, burn: number): void {
    const aged = dt * MOTES.pace
    for (let i = 0; i < MOTES.count; i++) {
      this.#life[i] = this.#life[i]! + aged
      if (this.#life[i]! < this.#span[i]! || this.#random() > aged * MOTES.rate * Math.min(1.5, burn)) continue
      this.#rise(i)
      this.#fill(i)
    }
  }
}
