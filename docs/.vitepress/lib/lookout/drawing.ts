import { Marks } from '../canvas/marks.ts'
import type { Geometry, Part } from '../canvas/part.ts'
import type { Tones } from '../canvas/tones.ts'
import * as common from '../common.ts'
import identity from '../rendered/identity.json' with { type: 'json' }
import { Blaze, PLUME } from './blaze.ts'
import type { Playing } from './flight.ts'
import { Measures } from './measures.ts'
import { Plane } from './plane.ts'

/**
 * The boxes the Lookout writes its readings into: the drone count, the
 * simulated time, the polarization, and the number of groups.
 */
export interface Readout {
  drones: HTMLElement
  groups: HTMLElement
  polarization: HTMLElement
  time: HTMLElement
}

/**
 * How the Lookout draws a flight: the pixels a bird is long at least and at
 * most, the meters it is drawn long between them, the rate per second the
 * flame rises and falls at, the gap to full or to none under which the flame's
 * strength settles there, and the seconds between two readings.
 */
export const VIEW = { bird: [3.5, 6.6], bird_m: 18, ease: 10, faint: 0.004, read: 0.25 } as const

/**
 * The flight a Lookout plays from the side, east across and height up, in a
 * view fixed on the hearth beneath the roost, every drone drawn as one of the
 * traced birds in the scheme's ink, and while `lit`, the flame drawn over the
 * hearth behind them. Beside the flight it reads the drone count, the time
 * flown, and the measures the composite reports for it into `readout` as the
 * flight plays.
 */
export class Lookout implements Part {
  lit = false
  readonly #blaze: Blaze
  readonly #marks: Pick<Marks, 'bird' | 'count'>
  #measures: Measures
  #plane = new Plane(0, 0)
  #playing: Playing
  readonly #readout: Readout
  #since = Infinity
  #strength = 0
  readonly #tones: Tones

  constructor(
    playing: Playing,
    readout: Readout,
    tones: Tones,
    marks: Pick<Marks, 'bird' | 'count'> = Marks.traced(tones, identity)
  ) {
    this.#playing = playing
    this.#readout = readout
    this.#tones = tones
    this.#marks = marks
    this.#blaze = new Blaze(tones)
    this.#measures = new Measures(playing.count, playing.reach)
  }

  /**
   * Writes the drone count, the time flown, and the measures into the readout.
   */
  #read(): void {
    const { count, positions, seconds, velocities } = this.#playing
    this.#readout.drones.textContent = count.toLocaleString('en-US')
    this.#readout.time.textContent = `${seconds.toFixed(1)} s`
    this.#readout.polarization.textContent = this.#measures.polarization(velocities).toFixed(2)
    this.#readout.groups.textContent = String(this.#measures.groups(positions))
  }

  fit(g: Pick<Geometry, 'h' | 'w'>): void {
    this.#plane = new Plane(g.h, g.w)
    this.#read()
  }

  paint(ctx: CanvasRenderingContext2D, g: Geometry, dpr: number): void {
    const { hearth, positions, velocities } = this.#playing
    const { ox, oy, scale } = this.#plane
    if (g.still) this.#strength = Number(this.lit)
    this.#plane.paint(ctx, g.scheme, this.#tones)
    this.#blaze.paint(ctx, this.#plane, PLUME, g.scheme, this.#strength)
    const length = common.clamp(scale * VIEW.bird_m, ...VIEW.bird)
    const ink = this.#tones.ink(g.scheme, 0.72)
    for (let at = 0, i = 0; at < positions.length; at += 3, i++) {
      this.#marks.bird(
        ctx,
        dpr,
        i % this.#marks.count,
        ox + (positions[at]! - hearth) * scale,
        oy - positions[at + 2]! * scale,
        Math.atan2(-velocities[at + 2]!, velocities[at]!),
        length,
        ink
      )
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
  }

  /**
   * Plays `playing` in place of the flight before, from its own start, in the
   * view the last fit set.
   */
  play(playing: Playing): void {
    this.#playing = playing
    this.#measures = new Measures(playing.count, playing.reach)
    this.#since = Infinity
    this.#read()
  }

  step(dt: number): void {
    this.#playing.play(dt)
    const lit = Number(this.lit)
    const eased = common.lerp(this.#strength, lit, Math.min(1, dt * VIEW.ease))
    this.#strength = Math.abs(lit - eased) < VIEW.faint ? lit : eased
    this.#blaze.step(dt)
    this.#since += dt
    if (this.#since < VIEW.read) return
    this.#since = 0
    this.#read()
  }
}
