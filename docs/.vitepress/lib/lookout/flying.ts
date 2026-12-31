import { FLIGHT } from '../front/flock.ts'
import { Flown } from '../front/flown.ts'
import { cresting } from '../front/slots.ts'
import type { Playing } from './flight.ts'

/**
 * The share of a zig's push to the side, from its start, a drone counts as
 * cresting for.
 */
const CREST = 0.55

/**
 * A flight of the package's composite flown in the page from the plan's seed,
 * under no push beside the slots, moving on by whole steps of the plan's
 * `step_s` and no more than the site's flocks fly a frame. Its first drone
 * ranks its senders as the flight launches, from where the flock opens, so
 * `ranks` names them before a step is flown, and no step flies differently
 * for it. A drone early in a zig's push to its side reads as cresting.
 */
export class Flying implements Playing {
  readonly count: number
  readonly hearth: number
  readonly positions: Float64Array
  readonly ranks: Int32Array
  readonly reach: number
  readonly velocities: Float64Array
  #clock = 0
  readonly #flown: Flown
  readonly #still: Float64Array

  constructor(count: number, seed: number) {
    this.count = count
    this.#flown = new Flown(count, seed)
    this.#still = new Float64Array(count * 3)
    this.hearth = this.#flown.composite.model.roost.center_m[0]!
    this.positions = this.#flown.composite.positions
    this.ranks = this.#flown.composite.ranks.subarray(0, this.#flown.composite.model.plan.neighbors)
    this.reach = 3 * this.#flown.composite.model.plan.spacing_m
    this.velocities = this.#flown.composite.velocities
    this.#flown.launch()
    this.#flown.composite.rank(0)
  }

  get seconds(): number {
    return this.#flown.seconds
  }

  /**
   * Tells whether `drone` is in the first `CREST` of a zig's push to its side,
   * read from the countdown the composite holds for it.
   */
  cresting(drone: number): boolean {
    const { forces, model } = this.#flown.composite
    return cresting(model.noise, forces[drone * 3]!, CREST)
  }

  play(dt: number): void {
    const step = this.#flown.composite.model.plan.step_s
    this.#clock += Math.min(dt, FLIGHT.stretch)
    for (; this.#clock >= step; this.#clock -= step) this.#flown.advance(this.#still)
  }
}
