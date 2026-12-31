import type { Marks } from '../canvas/marks.ts'
import type { Geometry, Part } from '../canvas/part.ts'
import type { Tones } from '../canvas/tones.ts'
import * as common from '../common.ts'
import { type Scheme, seriesOf } from '../identity.ts'
import { Blaze } from './blaze.ts'
import { type Column, type Plume, type View, PLUME, shaped } from './crest.ts'
import type { Playing } from './flight.ts'
import { Measures } from './measures.ts'
import { Plane } from './plane.ts'

/**
 * How the Lookout's controls set the drawing: whether the updraft arrows show
 * on the plume, whether a fire is set, whether the neighbor lines show, how
 * many times as fast the flight plays, and the shape the plume is drawn in.
 */
export interface Look {
  drafts: boolean
  lit: boolean
  marked: boolean
  pace: number
  plume: Plume
}

/**
 * What the Lookout reads from the flight it plays: the number of groups, the
 * polarization, the simulated time, and the view the flight is drawn in.
 */
export interface Reading {
  groups: number
  polarization: number
  seconds: number
  view: View
}

/**
 * How the Lookout draws a flight: the pixels a bird is long at least and at
 * most, the meters it is drawn long between them, the rate per second the
 * flame rises and falls at, the gap to full or to none under which the flame's
 * strength settles there, the pixels wide a neighbor line and the ring about
 * its drone are drawn, the pixels that ring spans, and the seconds between two
 * readings.
 */
export const VIEW = { bird: [3.5, 6.6], bird_m: 18, ease: 10, faint: 0.004, line: 1.2, read: 0.25, ring: 6 } as const

const kin = { dark: seriesOf(1, 'dark'), light: seriesOf(1, 'light') } as const

/**
 * The flight a Lookout plays from the side, east across and height up, in a
 * view fixed on the hearth beneath the roost and holding more meters the
 * larger the flock, every drone drawn as one of the birds `marks` holds in
 * the scheme's ink, and while a fire is set, the flame drawn over the hearth
 * behind them with a guide from its diamond's place to each axis.
 * Where the neighbor lines show, a line joins the first drone to each sender
 * it ranks. It hands what it reads from the flight to `report` as the flight
 * plays, in one record it writes over at each reading.
 */
export class Lookout implements Part {
  readonly #blaze: Blaze
  #look: Look = { drafts: false, lit: false, marked: false, pace: 1, plume: PLUME }
  readonly #marks: Pick<Marks, 'bird' | 'count'>
  #measures: Measures
  #plane = new Plane(0, 0)
  #playing: Playing
  readonly #reading: Reading = { groups: 0, polarization: 0, seconds: 0, view: this.#plane }
  readonly #report: (reading: Reading) => void
  #since = Infinity
  #standing: Column = shaped(PLUME, this.#plane)
  #strength = 0
  readonly #tones: Tones

  constructor(
    marks: Pick<Marks, 'bird' | 'count'>,
    playing: Playing,
    report: (reading: Reading) => void,
    tones: Tones
  ) {
    this.#playing = playing
    this.#report = report
    this.#tones = tones
    this.#marks = marks
    this.#blaze = new Blaze(tones)
    this.#measures = new Measures(playing.count, playing.reach)
  }

  /**
   * Stands the plume the look sets on the plane the flight is drawn on.
   */
  #place(): void {
    this.#standing = shaped(this.#look.plume, this.#plane)
  }

  /**
   * Reports the measures, the time flown, and the view.
   */
  #read(): void {
    const { positions, seconds, velocities } = this.#playing
    this.#reading.groups = this.#measures.groups(positions)
    this.#reading.polarization = this.#measures.polarization(velocities)
    this.#reading.seconds = seconds
    this.#reading.view = this.#plane
    this.#report(this.#reading)
  }

  /**
   * Draws a line from the first drone to each sender it ranks, and a ring
   * about it, in the scheme's second series color.
   */
  #trace(ctx: CanvasRenderingContext2D, scheme: Scheme): void {
    const { hearth, positions, ranks } = this.#playing
    if (!this.#look.marked || !ranks) return
    const { ox, oy, scale } = this.#plane
    const x = ox + (positions[0]! - hearth) * scale
    const y = oy - positions[2]! * scale
    ctx.strokeStyle = kin[scheme]
    ctx.lineWidth = VIEW.line
    ctx.beginPath()
    for (let rank = 0; rank < ranks.length; rank++) {
      const at = ranks[rank]! * 3
      if (at < 0) continue
      ctx.moveTo(x, y)
      ctx.lineTo(ox + (positions[at]! - hearth) * scale, oy - positions[at + 2]! * scale)
    }
    ctx.moveTo(x + VIEW.ring, y)
    ctx.arc(x, y, VIEW.ring, 0, Math.PI * 2)
    ctx.stroke()
  }

  /**
   * Draws the flight as `look` sets it.
   */
  dress(look: Look): void {
    this.#look = look
    this.#place()
  }

  fit(g: Pick<Geometry, 'h' | 'w'>): void {
    this.#plane = new Plane(g.h, g.w, this.#playing.count)
    this.#place()
    this.#read()
  }

  paint(ctx: CanvasRenderingContext2D, g: Geometry, dpr: number): void {
    const { hearth, positions, velocities } = this.#playing
    const { drafts, lit } = this.#look
    const { ox, oy, scale } = this.#plane
    if (g.still) this.#strength = Number(lit)
    this.#plane.paint(ctx, g.scheme, this.#tones)
    this.#blaze.paint(ctx, this.#plane, this.#standing, g.scheme, this.#strength, drafts)
    this.#plane.guide(ctx, g.scheme, this.#strength, this.#standing.x, this.#standing.y)
    this.#trace(ctx, g.scheme)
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
   * Plays `playing` in place of the flight before, from its own start, on the
   * plane its flock's size sets in the drawing the last fit held.
   */
  play(playing: Playing): void {
    this.#playing = playing
    this.#measures = new Measures(playing.count, playing.reach)
    this.#plane = new Plane(this.#plane.h, this.#plane.w, playing.count)
    this.#place()
    this.#since = Infinity
    this.#read()
  }

  step(dt: number): void {
    const { pace } = this.#look
    for (let turn = 0; turn < pace; turn++) this.#playing.play(dt)
    const lit = Number(this.#look.lit)
    const eased = common.lerp(this.#strength, lit, Math.min(1, dt * VIEW.ease))
    this.#strength = Math.abs(lit - eased) < VIEW.faint ? lit : eased
    this.#blaze.step(dt)
    this.#since += dt
    if (this.#since < VIEW.read) return
    this.#since = 0
    this.#read()
  }
}
