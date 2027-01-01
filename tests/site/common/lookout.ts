import { PLUME } from '../../../docs/.vitepress/lib/lookout/crest.ts'
import { type Look, type Reading, VIEW } from '../../../docs/.vitepress/lib/lookout/drawing.ts'
import type { Playing, Watched } from '../../../docs/.vitepress/lib/lookout/flight.ts'
import { DRONES } from '../../../docs/.vitepress/lib/lookout/flocks.ts'
import { Plane } from '../../../docs/.vitepress/lib/lookout/plane.ts'
import { Replayed } from '../../../docs/.vitepress/lib/lookout/replayed.ts'
import type { Browser } from './browser.ts'

/**
 * The look a Lookout's drawing holds before its controls set it: no updraft
 * arrows, no fire, no neighbor lines, the flight at its own speed, and the
 * plume a set fire is drawn as.
 */
export const LOOK: Look = { drafts: false, lit: false, marked: false, pace: 1, plume: PLUME, twin: false }

/**
 * Counts the curves of the flame's licks drawn so far on the stand-in browser.
 */
export const licks = (stand: Browser): number => stand.context['bezierCurveTo']?.mock.calls.length ?? 0

/**
 * Counts the straight lines the stand-in browser draws while `repaint` runs.
 */
export function lined(stand: Browser, repaint: () => void): number {
  const before = stand.context['lineTo']?.mock.calls.length ?? 0
  repaint()
  return (stand.context['lineTo']?.mock.calls.length ?? 0) - before
}

/**
 * Counts the rings drawn so far about the drone the neighbor lines start at.
 */
export const rings = (stand: Browser): number =>
  stand.context['arc']?.mock.calls.filter(([, , radius]) => radius === VIEW.ring).length ?? 0

/**
 * Keeps a copy of each reading a Lookout reports, the latest last, beside what
 * takes them.
 */
export function logged(): { readings: Reading[]; report: (reading: Reading) => void } {
  const readings: Reading[] = []
  return { readings, report: reading => readings.push({ ...reading }) }
}

/**
 * Answers as `thermur watch` does where it refuses a flight.
 */
export const refusal = (): Response => new Response(null, { status: 400 })

/**
 * Builds the frames `thermur watch` serves of a flight of `count` drones two
 * frames long.
 */
const framed = (count: number): Watched => ({
  drones: count,
  frame_s: 0.5,
  roost_m: [1000, 1000],
  spacing_m: 15,
  positions: Array.from({ length: count * 6 }, (_, at) => at),
  velocities: Array.from({ length: count * 6 }, () => 1)
})

/**
 * Answers as `thermur watch` does with a flight of `count` drones two frames
 * long.
 */
export const served = (count: number): Response => Response.json(framed(count))

/**
 * The view a Lookout 1,200 pixels across and 800 down draws the flight
 * `thermur watch` serves of the flock it opens on in, scaled to how far that
 * flight reaches.
 */
export const WATCHED = new Plane(800, 1200, DRONES.start, new Replayed(framed(DRONES.start)).extent)

/**
 * A flight of the drones standing still at `positions`, groups of them
 * reaching `reach` meters, its clock moved on by `play`, the first drone
 * ranking the senders `ranks` names where any are given.
 */
export function standing(positions: number[], reach = 45, ranks?: number[]): Playing {
  const flight = {
    count: positions.length / 3,
    hearth: 1000,
    north: 0,
    play: (dt: number) => {
      flight.seconds += dt
    },
    positions,
    reach,
    seconds: 0,
    velocities: positions.map((_, at) => Number(at % 3 === 0)),
    ...(ranks && { ranks })
  }
  return flight
}

/**
 * Builds the plane a drawing `h` by `w` holds for a flock no larger than the
 * one the Lookout opens on.
 */
export const viewed = ({ h, w }: { h: number; w: number }): Plane => new Plane(h, w)
