/**
 * A plume as what rises through it reads it, in pixels: its middle and its
 * half-width at a rise above the hearth, how tall it stands, how far down the
 * canvas its hearth lies, and how far east its middle leans per pixel of rise.
 */
export interface Updraft {
  center: (rise: number) => number
  high: number
  oy: number
  slope: number
  width: (rise: number) => number
}

/**
 * Draws the two dashed shells about `column` in the color the canvas holds,
 * the inner one first, each at its own of `alphas`, tilted with the plume's
 * lean and open at the hearth.
 */
export function shelled(ctx: CanvasRenderingContext2D, column: Updraft, alphas: readonly [number, number]): void {
  ctx.lineWidth = 1
  ctx.setLineDash([4, 5])
  for (let shell = 0; shell < 2; shell++) {
    const rise = column.high * (shell ? 0.96 : 0.65)
    ctx.globalAlpha = alphas[shell]!
    ctx.beginPath()
    ctx.ellipse(
      column.center(rise * 0.55),
      column.oy - rise * 0.52,
      Math.max(12, column.width(rise * 0.55) * (shell ? 1.28 : 0.95)),
      Math.max(16, rise * 0.56),
      Math.atan(column.slope) * 0.55,
      Math.PI * 0.95,
      Math.PI * 2.05
    )
    ctx.stroke()
  }
  ctx.setLineDash([])
}

/**
 * Draws the dashed line up the middle of `column` in the color the canvas
 * holds, from the hearth `ox` pixels across to the plume's top.
 */
export function spined(ctx: CanvasRenderingContext2D, column: Updraft, ox: number): void {
  ctx.lineWidth = 1.15
  ctx.setLineDash([5, 4])
  ctx.beginPath()
  ctx.moveTo(ox, column.oy)
  for (let step = 1; step <= 16; step++) {
    const rise = (step / 16) * column.high
    ctx.lineTo(column.center(rise), column.oy - rise)
  }
  ctx.stroke()
  ctx.setLineDash([])
}

/**
 * Draws the updraft arrows up `column` in the color the canvas holds: three
 * rows of three, each pointing along the plume's lean, the middle one longer
 * and the top row's outer two spread apart. A plume too short to hold the
 * arrows draws none.
 */
export function drafted(ctx: CanvasRenderingContext2D, column: Updraft): void {
  const { high, oy, slope } = column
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
