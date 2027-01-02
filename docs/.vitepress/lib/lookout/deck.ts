import { ref, shallowRef, triggerRef } from 'vue'

import { type Column, type Plume, PLUME, shaped } from './crest.ts'
import type { Look, Reading } from './drawing.ts'
import type { Playing } from './flight.ts'
import { DRONES, played } from './flocks.ts'
import { Plane } from './plane.ts'
import { LookoutStage } from './stage.ts'

/**
 * Reports whether `plume` holds the shape of `other`.
 */
const alike = (plume: Plume, other: Plume | undefined): boolean =>
  other !== undefined && plume.across === other.across && plume.breadth === other.breadth && plume.down === other.down

/**
 * What the Lookout's controls hold and do: the flock's size, the fire, whether
 * the flight playing was flown through that fire, the plume's shape, the
 * updraft arrows on it, the playback speed, the neighbor lines, whether the
 * flight playing holds the senders those lines join, and the latest reading of
 * the flight, each change carried to the drawing. It opens on a set fire, the
 * arrows shown, at twice the flight's own speed. A size let go, a press of the
 * fire, a shape given to
 * a plume not yet set, and a replay each fly the flight again from the same
 * seed, canceling the request for an earlier flight. A flight flown in the
 * page launches about the roost its plane holds and first shows with its
 * opening flown. A refusal leaves the
 * flight playing and restores the size, the fire, and the plume. Where it
 * refused a fire, the deck requests no further flight for that plume's shape
 * until a fire is set or `forget` marks a new drag or key press. If the
 * refused change interrupted the first flight's request, the deck requests the
 * flight it opens on once more.
 */
export class Deck {
  readonly drafts = ref(true)
  readonly fire = ref(true)
  readonly lit = ref(false)
  readonly marked = ref(false)
  readonly pace = ref(2)
  readonly plume = shallowRef<Plume>(PLUME)
  readonly ranked = ref(false)
  readonly reading = shallowRef<Reading>()
  readonly size = ref<number>(DRONES.start)
  readonly twin = ref(true)
  #drawing: LookoutStage | undefined
  #flown: number = DRONES.start
  #host: HTMLElement | undefined
  #refused: Plume | undefined
  #request: AbortController | undefined
  #served: string | null = null
  #settled: Plume = PLUME

  /**
   * The look the drawing takes, its flame lit only once the flight flown
   * through the fire is the one playing.
   */
  get #look(): Look {
    return {
      drafts: this.drafts.value,
      lit: this.lit.value,
      marked: this.marked.value,
      pace: this.pace.value,
      plume: this.plume.value,
      twin: this.twin.value
    }
  }

  /**
   * Plays `playing` on the drawing, building it in the host for the first
   * flight, and takes each reading in the one record the drawing writes over.
   */
  #play(playing: Playing): void {
    this.ranked.value = playing.ranks !== undefined
    if (this.#drawing) this.#drawing.play(playing)
    else {
      this.#drawing = new LookoutStage(this.#host!, playing, reading => {
        this.reading.value = reading
        triggerRef(this.reading)
      })
    }
    this.#drawing.dress(this.#look)
  }

  /**
   * The roost the plane of a flock of `count` drones holds in the host's box,
   * where a flight flown in the page launches ahead of its first frame.
   */
  #roost(count: number): Plane['roost'] {
    const { height, width } = this.#host!.getBoundingClientRect()
    return new Plane(Math.round(height), Math.round(width), count).roost
  }

  /**
   * The plume as it stands on the plane the flight playing is drawn on, once
   * a reading names that plane. Its meters follow the plane's scale, so a
   * larger flock reads a taller and broader plume under the same diamond.
   */
  get standing(): Column | undefined {
    const view = this.reading.value?.view
    return view && view.scale > 0 ? shaped(this.plume.value, view) : undefined
  }

  destroy(): void {
    this.#request?.abort()
    this.#drawing?.destroy()
  }

  /**
   * Shows or hides the clear-air flight without restarting either flock.
   */
  compare(): void {
    this.twin.value = !this.twin.value
    this.#drawing?.dress(this.#look)
  }

  /**
   * Flies `count` drones with the fire at `burning`.
   */
  async fly(count: number, burning = this.fire.value): Promise<void> {
    const retryDefault = !this.#drawing && this.#request !== undefined
    this.#request?.abort()
    this.#request = new AbortController()
    const { signal } = this.#request
    this.size.value = count
    this.fire.value = burning
    let playing: Playing
    try {
      playing = await played(count, this.#served, burning, signal, this.#roost(count))
    } catch {
      if (signal.aborted) return
      this.#request = undefined
      if (burning && !this.lit.value) this.#refused = this.plume.value
      this.size.value = this.#flown
      this.fire.value = this.lit.value
      this.plume.value = this.#settled
      if (retryDefault) await this.fly(this.#flown, true)
      return
    }
    if (signal.aborted) return
    this.#request = undefined
    this.#flown = count
    this.lit.value = burning
    this.#settled = this.plume.value
    if (burning) this.#refused = undefined
    this.#play(playing)
  }

  /**
   * Forgets the shape whose fire was refused, as a new drag or key press
   * begins, so giving that shape again requests its flight once more.
   */
  forget(): void {
    this.#refused = undefined
  }

  /**
   * Draws the flight into `host`, reading the address `thermur watch` serves
   * flights at from the page's own where it opened the page.
   */
  mount(host: HTMLElement): void {
    this.#host = host
    this.#served = new URLSearchParams(window.location.search).get('flight')
    void this.fly(this.size.value)
  }

  /**
   * Plays the flight `pace` times as fast.
   */
  quicken(pace: number): void {
    this.pace.value = pace
    this.#drawing?.dress(this.#look)
  }

  /**
   * Draws the plume in the shape `plume`, leaving the flight playing where a
   * fire is set and setting the fire where none is. A shape whose fire was
   * refused is left alone until `forget`, so a drag resting on it or a key
   * held down on it requests no further flight.
   */
  shape(plume: Plume): void {
    if (this.fire.value) {
      this.plume.value = plume
      if (this.lit.value) this.#settled = plume
      this.#drawing?.dress(this.#look)
    } else if (!alike(plume, this.#refused)) {
      this.plume.value = plume
      void this.fly(this.size.value, true)
    }
  }

  /**
   * Shows the neighbor lines where `marked` holds and the flight playing holds
   * their senders, and otherwise hides them.
   */
  trace(marked: boolean): void {
    this.marked.value = marked && this.ranked.value
    this.#drawing?.dress(this.#look)
  }

  /**
   * Shows the updraft arrows on the plume where `drafts` holds, and otherwise
   * hides them.
   */
  waft(drafts: boolean): void {
    this.drafts.value = drafts
    this.#drawing?.dress(this.#look)
  }
}
