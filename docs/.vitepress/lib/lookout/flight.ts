import * as common from '../common.ts'
import { FLIGHT } from '../front/flock.ts'

/**
 * The seconds a flight flies ahead of the first frame the Lookout draws of it,
 * which shows a flock already spread about its roost.
 */
export const OPENING = 4.6

/**
 * The power that leans each bird's draw toward the shorter length.
 */
const SKEW = 1.6

/**
 * Draws each of `count` drones the bird it is drawn as, one of `glyphs`, and
 * where its length falls between the shortest and the longest as a share,
 * from the seed of the site's flocks on a sequence apart from any flight's
 * own, a length first and a bird after it for each drone in turn.
 */
export function cast(count: number, glyphs: number): { glyphs: Uint8Array; lengths: Float32Array } {
  const random = common.mulberry(FLIGHT.seed)
  const drawn = { glyphs: new Uint8Array(count), lengths: new Float32Array(count) }
  for (let i = 0; i < count; i++) {
    drawn.lengths[i] = random() ** SKEW
    drawn.glyphs[i] = Math.floor(random() * glyphs)
  }
  return drawn
}

/**
 * A flight the Lookout plays: its drones' positions and velocities, each
 * drone's east, north, and height at three places of each in meters, and the
 * time it has flown, moved on by `play`. Its `hearth` is the meters east of the
 * roost's center, which a set fire is drawn beneath. Its `reach` is the longest hop two
 * drones of one group sit apart by, three of the flight's launch spacings as
 * the package's `Flight.grouped` sets it. Its `ranks` are the senders its first
 * drone ranks, `-1` past the last, left out where a flight does not hold them.
 * Its `cresting` tells whether a drone is early in a zig's push to its side,
 * left out where a flight does not hold its drones' zigs. Its `roost` sets the
 * roost it circles `height_m` above the ground on a disk of `radius_m`, left
 * out where a flight was flown elsewhere and its roost stands as flown.
 */
export interface Playing {
  readonly count: number
  cresting?: (drone: number) => boolean
  readonly hearth: number
  readonly positions: ArrayLike<number>
  readonly reach: number
  readonly seconds: number
  readonly velocities: ArrayLike<number>
  play: (dt: number) => void
  readonly ranks?: ArrayLike<number>
  roost?: (height_m: number, radius_m: number) => void
}

/**
 * The frames of one flight the package flew through its graph, as `thermur
 * watch` serves them: the flock's size, the seconds between two frames, the
 * launch spacing in meters, the roost's center in meters east and north, and
 * each frame's positions and velocities in turn, laid out as one flock's are.
 */
export interface Watched {
  drones: number
  frame_s: number
  positions: readonly number[]
  roost_m: readonly [number, number]
  spacing_m: number
  velocities: readonly number[]
}
