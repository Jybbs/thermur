import { Marks } from '../canvas/marks.ts'
import { Stage } from '../canvas/stage.ts'
import { Tones } from '../canvas/tones.ts'
import identity from '../rendered/identity.json' with { type: 'json' }
import { type Look, Lookout, type Reading } from './drawing.ts'
import type { Playing } from './flight.ts'

/**
 * Draws a Lookout playing `playing` into `host` on a stage of its own, its
 * drones as the identity's traced birds, the flight changed through `play`, what it reads handed to `report`, and its
 * look changed through `dress`. `destroy` releases every listener, observer,
 * frame, and canvas it holds.
 */
export class LookoutStage {
  readonly #part: Lookout
  readonly #stage: Stage

  constructor(host: HTMLElement, playing: Playing, report: (reading: Reading) => void, tones = new Tones()) {
    this.#part = new Lookout(Marks.traced(tones, identity), playing, report, tones)
    this.#stage = new Stage(host, [this.#part], { pinned: false })
  }

  destroy(): void {
    this.#stage.destroy()
  }

  /**
   * Draws the flight as `look` sets it, repainting at once.
   */
  dress(look: Look): void {
    this.#part.dress(look)
    this.#stage.repaint()
  }

  /**
   * Plays `playing` in place of the flight before, in the view the stage last
   * fitted to its canvas, repainting at once.
   */
  play(playing: Playing): void {
    this.#part.play(playing)
    this.#stage.repaint()
  }
}
