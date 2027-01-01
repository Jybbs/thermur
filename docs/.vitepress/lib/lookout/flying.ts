import { FLIGHT } from '../front/flock.ts'
import { Flown } from '../front/flown.ts'
import { type Model, cresting } from '../front/slots.ts'
import source from '../rendered/composite.json' with { type: 'json' }
import { type Playing, OPENING } from './flight.ts'

/**
 * The share of a zig's push to the side, from its start, a drone counts as
 * cresting for.
 */
const CREST = 0.55

/**
 * The most steps of one drone a flight flies of its opening before the page
 * takes its turn, a flock of more drones flying fewer steps in each slice. It
 * holds the whole opening of a flock of 300 drones.
 */
export const SLICE = 72_000

/**
 * Hands the page its turn, resolving at its next task.
 */
const rested = (): Promise<void> =>
  new Promise(resolve => {
    setTimeout(resolve)
  })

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
  readonly north: number
  readonly reach: number
  #clock = 0
  #flown: Flown
  #opened = false
  #played = false
  readonly #seed: number
  readonly #still: Float64Array

  constructor(count: number, seed: number) {
    this.count = count
    this.#seed = seed
    this.#still = new Float64Array(count * 3)
    this.hearth = source.roost.center_m[0]!
    this.north = source.roost.center_m[1]!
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
   * The steps of its opening the flight has yet to fly.
   */
  get #unopened(): number {
    return Math.round((OPENING - this.#flown.seconds) / source.plan.step_s)
  }

  /**
   * Flies `steps` steps under no push.
   */
  #fly(steps: number): void {
    for (let step = 0; step < steps; step++) this.#flown.advance(this.#still)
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

  /**
   * Flies the steps left of the flight's `OPENING` seconds ahead of its first
   * frame, `SLICE` steps of one drone at a time with a `rest` between two
   * slices, and rejects once `signal` is canceled.
   */
  async open(signal?: AbortSignal, rest: () => Promise<void> = rested): Promise<void> {
    const slice = Math.max(1, Math.floor(SLICE / this.count))
    const left = this.#unopened
    this.#opened = true
    this.#fly(Math.min(slice, left))
    if (left <= slice) return
    await rest()
    signal?.throwIfAborted()
    await this.open(signal, rest)
  }

  play(dt: number): void {
    const step = source.plan.step_s
    this.#clock += Math.min(dt, FLIGHT.stretch)
    for (; this.#clock >= step; this.#clock -= step) {
      this.#flown.advance(this.#still)
      this.#played = true
    }
  }

  /**
   * Stands the roost `height_m` above the ground on a disk of `radius_m`. A
   * flight none of whose frames has played launches again from its seed with
   * the plan's center at that height, flying its opening again where it had
   * flown one, and stands as it is where that roost is its own. A flight under
   * way keeps flying as the composite's roost draws it there.
   */
  roost(height_m: number, radius_m: number): void {
    const { roost } = this.#flown.composite
    if (roost.height_m === height_m && roost.radius_m === radius_m) return
    if (this.#played) {
      Object.assign(roost, { height_m, radius_m })
      return
    }
    const [east, north] = source.plan.center_m
    this.#flown = this.#launched({
      ...source,
      plan: { ...source.plan, center_m: [east!, north!, height_m] },
      roost: { ...source.roost, height_m, radius_m }
    })
    if (this.#opened) this.#fly(this.#unopened)
  }
}
