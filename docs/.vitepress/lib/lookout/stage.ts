import { Stage } from '../canvas/stage.ts'
import { Tones } from '../canvas/tones.ts'
import { Lookout, type Readout } from './drawing.ts'
import type { Playing } from './flight.ts'

/**
 * Draws a Lookout playing `playing` into `host` on a stage of its own, the
 * flight changed through `play`. `destroy` releases every listener, observer,
 * frame, and canvas it holds.
 */
export class LookoutStage {
  readonly #part: Lookout
  readonly #stage: Stage

  constructor(host: HTMLElement, playing: Playing, readout: Readout, tones = new Tones()) {
    this.#part = new Lookout(playing, readout, tones)
    this.#stage = new Stage(host, [this.#part], { pinned: false })
  }

  /**
   * Draws the flame over the hearth or takes it away, repainting at once.
   */
  burn(lit: boolean): void {
    this.#part.lit = lit
    this.#stage.repaint()
  }

  destroy(): void {
    this.#stage.destroy()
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
