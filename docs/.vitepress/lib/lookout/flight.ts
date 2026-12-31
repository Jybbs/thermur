/**
 * A flight the Lookout plays: its drones' positions and velocities, each
 * drone's east, north, and height at three places of each in meters, and the
 * time it has flown, moved on by `play`. Its `hearth` is the meters east of the
 * roost's center, which a set fire is drawn beneath. Its `reach` is the longest hop two
 * drones of one group sit apart by, three of the flight's launch spacings as
 * the package's `Flight.grouped` sets it. Its `ranks` are the senders its first
 * drone ranks, `-1` past the last, left out where a flight does not hold them.
 */
export interface Playing {
  readonly count: number
  readonly hearth: number
  readonly positions: ArrayLike<number>
  readonly reach: number
  readonly seconds: number
  readonly velocities: ArrayLike<number>
  play: (dt: number) => void
  readonly ranks?: ArrayLike<number>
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
