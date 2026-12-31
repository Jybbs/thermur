/**
 * A plume as its updraft arrows read it: its middle and its half-width, both
 * in pixels, at a rise in pixels above the hearth.
 */
export interface Updraft {
  center: (rise: number) => number
  width: (rise: number) => number
}

/**
 * Draws the updraft arrows up `column` in the color the canvas holds: three
 * rows of three, each pointing along the lean's `slope`, the middle one longer
 * and the top row's outer two spread apart. The hearth lies `oy` pixels down
 * the canvas under a plume `high` pixels tall, and a plume too short to hold
 * the arrows draws none.
 */
export function drafted(ctx: CanvasRenderingContext2D, column: Updraft, oy: number, high: number, slope: number): void {
  const reach = Math.min(oy - 18, high * 0.96)
  if (reach < 34) return
  const long = Math.hypot(slope, 1)
  ctx.lineWidth = 1.15
  for (let row = 1; row <= 3; row++) {
    const rise = (row / 3.5) * reach
    const half = column.width(rise) * 0.62
    for (let side = -1; side <= 1; side++) {
      const length = side ? 13 : 18
      const x0 = column.center(rise) + side * half
      const y0 = oy - rise
      const x1 = x0 + (slope / long) * length + (row === 3 ? side * 4 : 0)
      const y1 = y0 - length / long
      const turn = Math.atan2(y1 - y0, x1 - x0)
      ctx.beginPath()
      ctx.moveTo(x0, y0)
      ctx.lineTo(x1, y1)
      ctx.stroke()
      ctx.beginPath()
      ctx.moveTo(x1, y1)
      ctx.lineTo(x1 - 4.5 * Math.cos(turn - 0.55), y1 - 4.5 * Math.sin(turn - 0.55))
      ctx.lineTo(x1 - 4.5 * Math.cos(turn + 0.55), y1 - 4.5 * Math.sin(turn + 0.55))
      ctx.closePath()
      ctx.fill()
    }
  }
}
