import { type Paints, blot } from './paints.ts'

/**
 * How the hearth is drawn, in pixels: its half-width at least, the share of
 * the plume's foot its coals span, how far each collar mark starts and ends
 * outside them, the cold ash's two radii, the depth of the coals, and the
 * glow's radius at least and as a multiple of the coals' half-width.
 */
const HEARTH = { ash: [12, 3.5], coals: 0.92, collar: [2, 7], deep: 4.4, glow: [36, 2.4], least: 14 } as const

/**
 * Draws the hearth at `x` across and `y` down the canvas: a collar mark either
 * side of it on the ground line, and between them the glowing coals of a fire
 * whose plume stands `foot` pixels to each side, or cold ash where no fire is
 * set and no `foot` is given.
 */
export function hearthed(ctx: CanvasRenderingContext2D, paints: Paints, x: number, y: number, foot?: number): void {
  const { ash, coals, collar, deep, glow, least } = HEARTH
  const half = foot === undefined ? least : Math.max(least, foot * coals)
  ctx.save()
  ctx.strokeStyle = paints.collar
  ctx.lineWidth = 1.6
  ctx.beginPath()
  for (const side of [-1, 1]) {
    ctx.moveTo(x + side * (half + collar[1]), y + 1)
    ctx.lineTo(x + side * (half + collar[0]), y + 1)
  }
  ctx.stroke()
  if (foot === undefined) {
    ctx.fillStyle = paints.ash
    ctx.strokeStyle = paints.lead
    ctx.lineWidth = 1.2
    ctx.beginPath()
    ctx.ellipse(x, y, ash[0], ash[1], 0, 0, Math.PI * 2)
    ctx.fill()
    ctx.stroke()
  } else {
    const reach = Math.max(glow[0], half * glow[1])
    ctx.save()
    ctx.translate(x, y)
    ctx.scale(reach, reach)
    ctx.fillStyle = paints.glow
    ctx.beginPath()
    ctx.arc(0, 0, 1, Math.PI, 0)
    ctx.fill()
    ctx.restore()
    blot(ctx, paints.coals, x, y, half, deep)
  }
  ctx.restore()
}
