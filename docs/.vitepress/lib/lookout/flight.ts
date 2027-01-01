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
 * How far a whole flight reaches, in meters: the farthest a drone flies east
 * or west of the hearth, the mean height its drones fly at, and the highest
 * one flies.
 */
export interface Extent {
  across_m: number
  height_m: number
  top_m: number
}

/**
 * Finds the pixels one meter spans where a flight of `extent` is drawn in true
 * meters, its mean height `perch` pixels up a sky `sky` pixels high and `half`
 * pixels wide to each side of the hearth, and fewer pixels where its highest
 * drone or its farthest would otherwise leave the sky. A flight with no extent
 * gives no finite scale.
 */
export const fitted = ({ across_m, height_m, top_m }: Extent, perch: number, sky: number, half: number): number =>
  Math.min(perch / height_m, sky / top_m, half / across_m)

/**
 * A flight the Lookout plays: its drones' positions and velocities, each
 * drone's east, north, and height at three places of each in meters, and the
 * time it has flown, moved on by `play`. Its `hearth` and `north` give the
 * roost's center in meters east and north. Its optional clear-air twin
 * flies from the same seed. Its `reach` is the longest hop two
 * drones of one group sit apart by, three of the flight's launch spacings as
 * the package's `Flight.grouped` sets it. Its `ranks` are the senders its first
 * drone ranks, `-1` past the last, left out where a flight does not hold them.
 * Its `cresting` tells whether a drone is early in a zig's push to its side,
 * left out where a flight does not hold its drones' zigs. Its `roost` sets the
 * roost it circles `height_m` above the ground on a disk of `radius_m`, left
 * out where a flight was flown elsewhere and its roost stands as flown. Such a
 * flight holds its `extent`, which its plane is scaled to.
 */
export interface Playing {
  readonly clear?: Playing
  readonly count: number
  cresting?: (drone: number) => boolean
  readonly extent?: Extent
  readonly hearth: number
  readonly north: number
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
