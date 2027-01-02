import type { Tones } from '../canvas/tones.ts'
import * as common from '../common.ts'
import type { Scheme } from '../identity.ts'

/**
 * How the haze is drawn: the pixels across one cell of its grid, the opacity
 * of its hottest cell out of 255 in each scheme, and the shares of full heat
 * its opacity eases in between.
 */
const HAZE = { cell: 10, eased: [0.03, 0.9], strong: { dark: 132, light: 84 } } as const

/**
 * The glow of hot air about a flame, read on a coarse grid and drawn smoothed
 * up to the drawing's size. It holds one small canvas and one grid of pixels
 * for the size it was last fitted to, and writes over both on every frame.
 */
export class Haze {
  #canvas: HTMLCanvasElement | undefined
  #cols = 0
  readonly #cool: readonly number[]
  #image: ImageData | undefined
  #rows = 0
  readonly #warm: readonly number[]

  constructor(tones: Tones) {
    this.#cool = common.channels(tones.heat[0]!)
    this.#warm = common.channels(tones.heat[2]!)
  }

  /**
   * Sizes the grid to cover a drawing `w` pixels across and `h` down, letting
   * go of the canvas and the pixels a grid of another size held.
   */
  fit(h: number, w: number): void {
    const cols = Math.ceil(w / HAZE.cell) + 1
    const rows = Math.ceil(h / HAZE.cell) + 1
    if (cols === this.#cols && rows === this.#rows) return
    this.#cols = cols
    this.#rows = rows
    this.#canvas = undefined
  }

  /**
   * Paints the haze in `scheme`, each cell colored and shown by the share of
   * full heat `heat` reads at the pixels across and down it stands at, on the
   * canvas and the pixels it builds the first time a grid of this size paints.
   */
  paint(ctx: CanvasRenderingContext2D, scheme: Scheme, heat: (x: number, y: number) => number): void {
    if (!this.#canvas) {
      this.#canvas = document.createElement('canvas')
      this.#canvas.width = this.#cols
      this.#canvas.height = this.#rows
      this.#image = this.#canvas.getContext('2d')!.createImageData(this.#cols, this.#rows)
    }
    const { cell, eased, strong } = HAZE
    const pixels = this.#image!.data
    for (let at = 0, row = 0; row < this.#rows; row++) {
      for (let col = 0; col < this.#cols; col++, at += 4) {
        const hot = heat(col * cell, row * cell)
        for (let channel = 0; channel < 3; channel++) {
          pixels[at + channel] = common.lerp(this.#warm[channel]!, this.#cool[channel]!, 1 - hot)
        }
        pixels[at + 3] = strong[scheme] * common.smoothstep(eased[0], eased[1], hot)
      }
    }
    this.#canvas.getContext('2d')!.putImageData(this.#image!, 0, 0)
    ctx.imageSmoothingEnabled = true
    ctx.drawImage(this.#canvas, -cell / 2, -cell / 2, this.#cols * cell, this.#rows * cell)
  }
}
