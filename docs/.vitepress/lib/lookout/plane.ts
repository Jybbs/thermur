import type { Tones } from '../canvas/tones.ts'
import { FLIGHT } from '../front/flock.ts'
import { type Scheme, shadeOf } from '../identity.ts'
import source from '../rendered/composite.json' with { type: 'json' }
import { type Extent, fitted } from './flight.ts'
import { DRONES } from './flocks.ts'

interface Tick {
  at: number
  label: string
}

/**
 * The view the Lookout holds: the pixels under the ground line its labels
 * stand in, the share of the drawing's height kept clear above the sky and
 * the most pixels that takes, the pixels under the drawing's top its highest
 * meter label stays, the share of its width kept clear at each side and the
 * most pixels that takes, the pixels across under which a drawing counts as
 * narrow, the share of the sky's height the roost stands above the ground, the
 * least share of the site's bird lengths a plane drawn small
 * keeps, the fewest pixels the launch spacing is drawn long, the grid lines
 * a narrow drawing and a wider one aim to hold across the shorter of the
 * sky's two spans, and the launch spacings the sky spans at the flock the
 * Lookout opens on.
 */
const PLANE = {
  foot: 24,
  head: [0.055, 22],
  highest: 18,
  margin: [0.045, 26],
  narrow: 500,
  roost: 0.55,
  shrink: 0.62,
  spacing: 3,
  ticks: [3, 5],
  wide: 150
} as const
/**
 * The pixels about a crest its diamond and tag cover, where no meter label is
 * written up the hearth's vertical: how near that vertical the crest stands
 * across, and how far above and below the crest the labels stay away.
 */
const COVER = { above: 54, below: 30, near: 135 } as const
/**
 * The pixels across from which the height axis is named beside the hearth's
 * vertical, a narrower drawing naming it at its east edge clear of the
 * hearth's tag.
 */
const NAMED = 540
/**
 * How strongly the plane's ink is drawn in the light scheme and the dark: the
 * strip under the ground line, the grid, the ground line, the hearth's
 * vertical, the ticks, the meter labels, the names of the axes, and the
 * hearth's name in the lead color.
 */
const INKS = {
  axes: { dark: 0.45, light: 0.5 },
  grid: { dark: 0.055, light: 0.055 },
  ground: { dark: 0.28, light: 0.28 },
  hearth: { dark: 0.9, light: 0.92 },
  meters: { dark: 0.48, light: 0.52 },
  strip: { dark: 0.03, light: 0.035 },
  ticks: { dark: 0.3, light: 0.3 },
  upright: { dark: 0.17, light: 0.17 }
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
 * Finds the meters between two grid lines of a span `span_m` meters long that
 * aims to hold `ticks` of them: the 1, 2, 5, or 10 times a power of ten
 * nearest the even share, never under 20 meters' worth.
 */
function stepped(span_m: number, ticks: number): number {
  const even = Math.max(20, span_m / Math.max(2, ticks))
  const power = 10 ** Math.floor(Math.log10(even))
  const over = even / power
  return (over <= 1.5 ? 1 : over <= 3.2 ? 2 : over <= 7 ? 5 : 10) * power
}

/**
 * The side view of a flock of `count` drones in a drawing `w` by `h`: the
 * hearth at the middle of its ground line, at the pixels `ox` and `oy`, the
 * sky a plume is shaped in between the pixels `left` and `right` and down from
 * `top`, the pixels one meter spans, the same across and up, the pixels the
 * launch `spacing` is drawn long, and the pixels a `bird` is drawn long at
 * least and at most, the site's own lengths shortened as the spacing is and
 * never under `PLANE.shrink` of them. The launch spacing is drawn
 * `1 / PLANE.wide` of the sky's width long, never longer than the site's
 * flocks draw it, and a flock larger than the one the Lookout opens on draws
 * it shorter by the cube root of how many times as large it is, to a tenth of
 * a pixel, so the plane holds more meters the larger its flock. Its grid
 * steps by the round number of meters that sets about `PLANE.ticks` lines
 * across the shorter of the sky's two spans. Its `roost` is where a flight
 * flown for it circles, in meters: `PLANE.roost` of the sky's height above the
 * ground, on a disk spanning the site's `FLIGHT.reach` of half the sky's
 * width, left out of a drawing with no room. A flight flown elsewhere gives
 * its `extent`, and the plane then holds the meters that stand that flight's
 * mean height where the roost stands and keep every drone of it in the sky,
 * whatever its flock's size, its birds drawn no longer than the site's.
 */
export class Plane {
  readonly bird: readonly [number, number]
  readonly h: number
  readonly left: number
  readonly ox: number
  readonly oy: number
  readonly right: number
  readonly roost?: { height_m: number; radius_m: number }
  readonly scale: number
  readonly spacing: number
  readonly top: number
  readonly w: number
  readonly #across: Tick[] = []
  readonly #gap: number
  readonly #up: Tick[] = []

  constructor(h: number, w: number, count: number = DRONES.start, extent?: Extent) {
    const [share, most] = PLANE.margin
    const [above, room] = PLANE.head
    this.left = Math.min(most, w * share)
    this.right = w - this.left
    this.top = Math.min(room, h * above)
    this.h = h
    this.w = w
    this.ox = w / 2
    this.oy = h - PLANE.foot
    const spacing = Math.min(FLIGHT.spacing, Math.max(PLANE.spacing, (this.right - this.left) / PLANE.wide))
    const sky = this.oy - this.top
    const fit = extent ? fitted(extent, PLANE.roost * sky, sky, (this.right - this.left) / 2) : Infinity
    this.spacing = Number.isFinite(fit)
      ? fit * source.plan.spacing_m
      : Math.round(spacing * Math.min(1, Math.cbrt(DRONES.start / count)) * 10) / 10
    const shrink = Math.min(1, Math.max(this.spacing / FLIGHT.spacing, PLANE.shrink))
    this.bird = [FLIGHT.size[0] * shrink, FLIGHT.size[1] * shrink]
    this.scale = this.oy > 0 && w > 0 ? this.spacing / source.plan.spacing_m : 0
    if (this.scale <= 0) {
      this.#gap = 0
      return
    }
    this.roost = {
      height_m: (PLANE.roost * (this.oy - this.top)) / this.scale,
      radius_m: (FLIGHT.reach * (this.right - this.left)) / 2 / this.scale
    }
    const span = Math.min(this.right - this.left, this.oy - this.top) / this.scale
    const step = stepped(span * 0.95, PLANE.ticks[Number(w >= PLANE.narrow)]!)
    this.#gap = step * this.scale
    for (let m = step; m * this.scale < this.ox - 30; m += step) {
      this.#across.push({ at: this.ox - m * this.scale, label: `−${m}m` })
      this.#across.push({ at: this.ox + m * this.scale, label: `+${m}m` })
    }
    for (let m = step; this.oy - m * this.scale > PLANE.highest; m += step) {
      this.#up.push({ at: this.oy - m * this.scale, label: `+${m}m` })
    }
  }

  #grid(ctx: CanvasRenderingContext2D): void {
    ctx.beginPath()
    for (let reach = this.#gap; reach < this.ox; reach += this.#gap) {
      for (const x of [this.ox - reach, this.ox + reach]) {
        ctx.moveTo(x, 0)
        ctx.lineTo(x, this.oy)
      }
    }
    for (let y = this.oy - this.#gap; y > 0; y -= this.#gap) {
      ctx.moveTo(0, y)
      ctx.lineTo(this.w, y)
    }
    ctx.stroke()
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
   * names of the two axes, and the hearth's name under the ground line. A
   * plume's `crest` standing near the hearth's vertical keeps its tick and
   * leaves off the meters its diamond and tag would cover.
   */
  paint(ctx: CanvasRenderingContext2D, scheme: Scheme, tones: Tones, crest?: { x: number; y: number }): void {
    if (this.#gap <= 0) return
    const { h, ox, oy, w } = this
    ctx.save()
    ctx.fillStyle = tones.ink(scheme, INKS.strip[scheme])
    ctx.fillRect(0, oy, w, h - oy)
    ctx.lineWidth = 1
    ctx.strokeStyle = tones.ink(scheme, INKS.grid[scheme])
    this.#grid(ctx)

    ctx.lineWidth = 1.2
    ctx.strokeStyle = tones.ink(scheme, INKS.ground[scheme])
    ctx.beginPath()
    ctx.moveTo(0, oy)
    ctx.lineTo(w, oy)
    ctx.stroke()
    ctx.lineWidth = 1
    ctx.strokeStyle = tones.ink(scheme, INKS.upright[scheme])
    ctx.beginPath()
    ctx.moveTo(ox, 0)
    ctx.lineTo(ox, oy)
    ctx.stroke()

    ctx.font = '500 10px "JetBrains Mono", ui-monospace, monospace'
    ctx.fillStyle = tones.ink(scheme, INKS.meters[scheme])
    ctx.strokeStyle = tones.ink(scheme, INKS.ticks[scheme])
    this.#meters(ctx, crest)
    this.#names(ctx, scheme, tones)
    ctx.restore()
  }

  /**
   * Draws a tick at each grid line along the ground and up the hearth's
   * vertical and writes its meters beside it, leaving off the meters a
   * `crest` near that vertical covers.
   */
  #meters(ctx: CanvasRenderingContext2D, crest?: { x: number; y: number }): void {
    const { ox, oy } = this
    ctx.textAlign = 'center'
    ctx.textBaseline = 'top'
    ctx.beginPath()
    for (const { at, label } of this.#across) {
      ctx.moveTo(at, oy - 3.5)
      ctx.lineTo(at, oy + 3.5)
      ctx.fillText(label, at, oy + 6)
    }
    const covered = crest !== undefined && Math.abs(crest.x - ox) < COVER.near
    ctx.textAlign = 'left'
    ctx.textBaseline = 'middle'
    for (const { at, label } of this.#up) {
      ctx.moveTo(ox - 3.5, at)
      ctx.lineTo(ox + 3.5, at)
      if (covered && at >= crest.y - COVER.above && at <= crest.y + COVER.below) continue
      ctx.fillText(label, ox + 6, at)
    }
    ctx.stroke()
  }

  /**
   * Writes the hearth's name under the ground line and the names of the two
   * axes, the height axis beside the hearth's vertical or at the east edge of
   * a narrow drawing.
   */
  #names(ctx: CanvasRenderingContext2D, scheme: Scheme, tones: Tones): void {
    const { ox, oy, w } = this
    ctx.fillStyle = lead[scheme]
    ctx.globalAlpha = INKS.hearth[scheme]
    ctx.textAlign = 'center'
    ctx.textBaseline = 'top'
    ctx.fillText('0,0 HEARTH', ox, oy + 6)
    ctx.globalAlpha = 1
    ctx.fillStyle = tones.ink(scheme, INKS.axes[scheme])
    ctx.textAlign = 'right'
    ctx.textBaseline = 'bottom'
    ctx.fillText('WIDTH / LEAN +X', w - 10, oy - 6)
    ctx.textBaseline = 'top'
    if (w >= NAMED) {
      ctx.textAlign = 'left'
      ctx.fillText('+Y HEIGHT', ox + 7, 10)
    } else ctx.fillText('+Y HEIGHT', w - 10, 10)
  }
}
