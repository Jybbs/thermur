import { lerp } from '../common.ts'
import type { Extent, Playing, Watched } from './flight.ts'

/**
 * Measures how far the drones of `watched` reach over all its frames.
 */
function spanned({ positions, roost_m }: Watched): Extent {
  const extent = { across_m: 0, height_m: 0, top_m: 0 }
  for (let at = 0; at < positions.length; at += 3) {
    extent.across_m = Math.max(extent.across_m, Math.abs(positions[at]! - roost_m[0]))
    extent.height_m += positions[at + 2]! / (positions.length / 3)
    extent.top_m = Math.max(extent.top_m, positions[at + 2]!)
  }
  return extent
}

/**
 * A flight `thermur watch` served, played between its frames by straight
 * lines and held on its last frame once it ends, its first frame kept the
 * seconds between two frames after the launch. Its `extent` is measured over
 * every frame served, at the heights the package flew.
 */
export class Replayed implements Playing {
  readonly count: number
  readonly extent: Extent
  readonly hearth: number
  readonly north: number
  readonly positions: Float64Array
  readonly reach: number
  readonly velocities: Float64Array
  #seconds = 0
  readonly #watched: Watched

  constructor(watched: Watched) {
    this.count = watched.drones
    this.extent = spanned(watched)
    this.hearth = watched.roost_m[0]
    this.north = watched.roost_m[1]
    this.reach = 3 * watched.spacing_m
    this.positions = new Float64Array(watched.drones * 3)
    this.velocities = new Float64Array(watched.drones * 3)
    this.#watched = watched
    this.play(0)
  }

  get seconds(): number {
    return this.#seconds + this.#watched.frame_s
  }

  play(dt: number): void {
    const { frame_s, positions, velocities } = this.#watched
    const block = this.positions.length
    const last = positions.length / block - 1
    this.#seconds = Math.min(this.#seconds + dt, last * frame_s)
    const frame = Math.min(Math.floor(this.#seconds / frame_s), Math.max(last - 1, 0))
    const share = Math.min(this.#seconds / frame_s - frame, 1)
    const from = frame * block
    const to = Math.min(frame + 1, last) * block
    for (let k = 0; k < block; k++) {
      this.positions[k] = lerp(positions[from + k]!, positions[to + k]!, share)
      this.velocities[k] = lerp(velocities[from + k]!, velocities[to + k]!, share)
    }
  }
}
