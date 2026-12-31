import { FLIGHT } from '../front/flock.ts'
import { Flown } from '../front/flown.ts'
import { type Model, cresting } from '../front/slots.ts'
import source from '../rendered/composite.json' with { type: 'json' }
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
  readonly reach: number
  #clock = 0
  #flown: Flown
  readonly #seed: number
  readonly #still: Float64Array

  constructor(count: number, seed: number) {
    this.count = count
    this.#seed = seed
    this.#still = new Float64Array(count * 3)
    this.hearth = source.roost.center_m[0]!
    this.reach = 3 * source.plan.spacing_m
    this.#flown = this.#launched(source)
  }

  get positions(): Float64Array {
    return this.#flown.composite.positions
  }

  get ranks(): Int32Array {
    return this.#flown.composite.ranks.subarray(0, source.plan.neighbors)
  }

  get seconds(): number {
    return this.#flown.seconds
  }

  get velocities(): Float64Array {
    return this.#flown.composite.velocities
  }

  /**
   * Launches the flight of `model` from the seed, its first drone ranking its
   * senders where the flock opens.
   */
  #launched(model: Model): Flown {
    const flown = new Flown(this.count, this.#seed, model)
    flown.launch()
    flown.composite.rank(0)
    return flown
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
    const step = source.plan.step_s
    this.#clock += Math.min(dt, FLIGHT.stretch)
    for (; this.#clock >= step; this.#clock -= step) this.#flown.advance(this.#still)
  }

  /**
   * Stands the roost `height_m` above the ground on a disk of `radius_m`. A
   * flight that has flown no step launches again from its seed with the plan's
   * center at that height, and one under way keeps flying as the composite's
   * roost draws it there.
   */
  roost(height_m: number, radius_m: number): void {
    if (this.#flown.seconds > 0) {
      Object.assign(this.#flown.composite.roost, { height_m, radius_m })
      return
    }
    const [east, north] = source.plan.center_m
    this.#flown = this.#launched({
      ...source,
      plan: { ...source.plan, center_m: [east!, north!, height_m] },
      roost: { ...source.roost, height_m, radius_m }
    })
  }
}
