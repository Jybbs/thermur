import type { Marks } from '../canvas/marks.ts'
import type { Geometry, Part } from '../canvas/part.ts'
import { type Tones, translucent } from '../canvas/tones.ts'
import { apart } from '../common.ts'
import { type Scheme, seriesOf, shadeOf } from '../identity.ts'
import { Blaze } from './blaze.ts'
import { type Column, type Plume, type View, PLUME, excess, released, shaped } from './crest.ts'
import { type Playing, cast } from './flight.ts'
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
  twin: boolean
}

/**
 * What the Lookout reads from the flight it plays: the number of groups, the
 * polarization, the simulated time, and the view the flight is drawn in.
 */
export interface Reading {
  apart: number
  clear: number
  groups: number
  heat: number
  heated: number
  peak: number
  polarization: number
  seconds: number
  view: View
}

/**
 * How the Lookout draws a flight: how strongly a bird's ink is drawn, the
 * pixels wide a neighbor line and the ring about its drone are drawn, the
 * seconds between two readings, and the pixels that ring spans.
 */
export const VIEW = { ink: 0.88, line: 1.2, read: 0.25, ring: 6 } as const

const kin = { dark: seriesOf(1, 'dark'), light: seriesOf(1, 'light') } as const
const clearInk = { dark: translucent(kin.dark, 0.5), light: translucent(kin.light, 0.48) } as const
const zig = { dark: shadeOf('warning', 'dark'), light: shadeOf('lead', 'light') } as const

/**
 * The flight a Lookout plays from the side, east across and height up, in a
 * view fixed on the hearth beneath the roost and holding more meters the
 * larger the flock, every drone drawn as one of the birds `marks` holds in
 * the scheme's ink, and while a fire is set, the flame drawn over the hearth
 * behind them with a guide from its diamond's place to each axis. Each drone
 * keeps one bird and one length through a flight, both drawn from the seed of
 * the site's flocks on a sequence apart from the flight's own, the lengths
 * between the site's two and shorter on a plane drawn small. A drone the
 * flight reads as cresting is drawn in the zig's color.
 * Where the neighbor lines show, a line joins the first drone to each sender
 * it ranks. It hands what it reads from the flight to `report` as the flight
 * plays, in one record it writes over at each reading.
 */
export class Lookout implements Part {
  #birds: ReturnType<typeof cast>
  readonly #blaze: Blaze
  #look: Look = { drafts: false, lit: false, marked: false, pace: 1, plume: PLUME, twin: false }
  readonly #marks: Pick<Marks, 'bird' | 'count'>
  #measures: Measures
  #plane = new Plane(0, 0)
  #playing: Playing
  readonly #reading: Reading = {
    apart: 0,
    clear: 0,
    groups: 0,
    heat: 0,
    heated: 0,
    peak: 0,
    polarization: 0,
    seconds: 0,
    view: this.#plane
  }
  readonly #report: (reading: Reading) => void
  #since = Infinity
  #standing: Column = shaped(PLUME, this.#plane)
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
    this.#birds = cast(playing.count, marks.count)
  }

  /**
   * Stands the plume the look sets on the plane the flight is drawn on.
   */
  #place(): void {
    this.#standing = shaped(this.#look.plume, this.#plane)
  }

  /**
   * Stands the flight's roost where the plane holds it, for a flight that
   * takes one.
   */
  #perch(): void {
    const { roost } = this.#plane
    if (!roost) return
    this.#playing.roost?.(roost.height_m, roost.radius_m)
    this.#playing.clear?.roost?.(roost.height_m, roost.radius_m)
  }

  /**
   * Samples the air at a drone's position without passing it to the controller.
   */
  #rise(at: number): number {
    if (!this.#look.lit) return 0
    const { hearth, north, positions } = this.#playing
    return excess(
      this.#standing,
      this.#plane.scale,
      positions[at]! - hearth,
      positions[at + 1]! - north,
      positions[at + 2]!
    )
  }

  /**
   * Reports the measures, the time flown, and the view.
   */
  #read(): void {
    const { clear = this.#playing, count, positions, seconds, velocities } = this.#playing
    let distance = 0,
      heated = 0,
      peak = 0
    for (let at = 0; at < positions.length; at += 3) {
      const rise = this.#rise(at)
      distance += apart(at, positions, clear.positions, at)
      if (rise >= 1) heated++
      peak = Math.max(peak, rise)
    }
    this.#reading.apart = distance / count
    this.#reading.clear = this.#measures.polarization(clear.velocities)
    this.#reading.heat = this.#look.lit && this.#plane.scale > 0 ? released(this.#standing.height_m) : 0
    this.#reading.heated = heated / count
    this.#reading.peak = peak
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
    const changed = look.lit !== this.#look.lit || look.plume !== this.#look.plume
    this.#look = look
    this.#place()
    if (changed) this.#read()
  }

  fit(g: Pick<Geometry, 'h' | 'w'>): void {
    this.#plane = new Plane(g.h, g.w, this.#playing.count, this.#playing.extent)
    this.#blaze.fit(g)
    this.#place()
    this.#perch()
    this.#read()
  }

  paint(ctx: CanvasRenderingContext2D, g: Geometry, dpr: number): void {
    const { drafts, lit, twin } = this.#look
    this.#plane.paint(ctx, g.scheme, this.#tones, lit ? this.#standing : undefined)
    this.#plane.guide(ctx, g.scheme, Number(lit), this.#standing.x, this.#standing.y)
    this.#blaze.paint(ctx, this.#plane, this.#standing, g.scheme, lit, drafts)
    this.#trace(ctx, g.scheme)
    if (twin) this.#flock(ctx, g.scheme, dpr, this.#playing.clear ?? this.#playing, true)
    this.#flock(ctx, g.scheme, dpr, this.#playing, false)
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
  }

  #flock(ctx: CanvasRenderingContext2D, scheme: Scheme, dpr: number, flight: Playing, twin: boolean): void {
    const { hearth, positions, velocities } = flight
    const { bird, ox, oy, scale } = this.#plane
    const { glyphs, lengths } = this.#birds
    const ink = this.#tones.ink(scheme, VIEW.ink)
    for (let at = 0, i = 0; at < positions.length; at += 3, i++) {
      const rise = twin ? 0 : this.#rise(at)
      const color = twin
        ? clearInk[scheme]
        : flight.cresting?.(i)
          ? zig[scheme]
          : rise >= 1
            ? this.#tones.flock(scheme, rise / (1 + rise), 0.92)
            : ink
      this.#marks.bird(
        ctx,
        dpr,
        glyphs[i]!,
        ox + (positions[at]! - hearth) * scale,
        oy - positions[at + 2]! * scale,
        Math.atan2(-velocities[at + 2]!, velocities[at]!),
        bird[0] + (bird[1] - bird[0]) * lengths[i]!,
        color
      )
    }
  }

  /**
   * Plays `playing` in place of the flight before, from its own start, on the
   * plane its flock's size sets in the drawing the last fit held.
   */
  play(playing: Playing): void {
    this.#playing = playing
    this.#measures = new Measures(playing.count, playing.reach)
    this.#birds = cast(playing.count, this.#marks.count)
    this.#plane = new Plane(this.#plane.h, this.#plane.w, playing.count, playing.extent)
    this.#blaze.restart()
    this.#place()
    this.#perch()
    this.#since = Infinity
    this.#read()
  }

  step(dt: number): void {
    const { pace } = this.#look
    for (let turn = 0; turn < pace; turn++) {
      this.#playing.play(dt)
      this.#playing.clear?.play(dt)
    }
    this.#blaze.step(dt * pace)
    this.#since += dt
    if (this.#since < VIEW.read) return
    this.#since = 0
    this.#read()
  }
}
