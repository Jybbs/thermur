import { ref, shallowRef, triggerRef } from 'vue'

import { type Plume, PLUME } from './blaze.ts'
import type { Look, Reading } from './drawing.ts'
import type { Playing } from './flight.ts'
import { DRONES, played } from './flocks.ts'
import { LookoutStage } from './stage.ts'

/**
 * What the Lookout's controls hold and do: the flock's size, the fire, the
 * plume's shape, the playback speed, the neighbor lines, whether the flight
 * playing holds the senders those lines join, and the latest reading of the
 * flight, each change carried to the drawing. A size let go, a press of the
 * fire, a shape given to a plume not yet set, and a replay each fly the flight
 * again from the same seed, canceling the request for an earlier flight. A
 * refusal leaves the flight playing and restores the size and the fire. If the
 * refused change interrupted the first flight's request, the deck requests the
 * default once more.
 */
export class Deck {
  readonly fire = ref(false)
  readonly marked = ref(false)
  readonly pace = ref(1)
  readonly plume = shallowRef<Plume>(PLUME)
  readonly ranked = ref(false)
  readonly reading = shallowRef<Reading>()
  readonly size = ref<number>(DRONES.value)
  #drawing: LookoutStage | undefined
  #flown: number = DRONES.value
  #host: HTMLElement | undefined
  #lit = false
  #request: AbortController | undefined
  #served: string | null = null

  /**
   * The look the drawing takes, its flame lit only once the flight flown
   * through the fire is the one playing.
   */
  get #look(): Look {
    return { lit: this.#lit, marked: this.marked.value, pace: this.pace.value, plume: this.plume.value }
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

  destroy(): void {
    this.#request?.abort()
    this.#drawing?.destroy()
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
      playing = await played(count, this.#served, burning, signal)
    } catch {
      if (signal.aborted) return
      this.#request = undefined
      this.size.value = this.#flown
      this.fire.value = this.#lit
      if (retryDefault) await this.fly(this.#flown, this.#lit)
      return
    }
    if (signal.aborted) return
    this.#request = undefined
    this.#flown = count
    this.#lit = burning
    this.#play(playing)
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
   * fire is set and setting the fire where none is.
   */
  shape(plume: Plume): void {
    this.plume.value = plume
    if (this.fire.value) this.#drawing?.dress(this.#look)
    else void this.fly(this.size.value, true)
  }

  /**
   * Shows the neighbor lines where `marked` holds and the flight playing holds
   * their senders, and otherwise hides them.
   */
  trace(marked: boolean): void {
    this.marked.value = marked && this.ranked.value
    this.#drawing?.dress(this.#look)
  }
}
