/**
 * A two-dimensional SVG coordinate.
 */
export interface Coord {
  x : number
  y : number
}

/**
 * Formats one cubic Bezier segment between `start` and `end` with midpoint
 * tangents along the horizontal (`vertical = false`) or vertical axis.
 */
const segment = (start: Coord, end: Coord, vertical: boolean): string => {
  if (vertical) {
    const midY = (start.y + end.y) / 2
    return ` C${start.x.toFixed(1)},${midY.toFixed(1)} ${end.x.toFixed(1)},${midY.toFixed(1)} ${end.x.toFixed(1)},${end.y.toFixed(1)}`
  }
  const midX = (start.x + end.x) / 2
  return ` C${midX.toFixed(1)},${start.y.toFixed(1)} ${midX.toFixed(1)},${end.y.toFixed(1)} ${end.x.toFixed(1)},${end.y.toFixed(1)}`
}

/**
 * Builds an SVG cubic Bezier path with midpoint tangents through `points`.
 */
export const smoothPath = (points: readonly Coord[], vertical: boolean): string => {
  if (points.length === 0) return ''
  let path = `M${points[0]!.x.toFixed(1)},${points[0]!.y.toFixed(1)}`
  for (let index = 0; index < points.length - 1; index += 1) {
    path += segment(points[index]!, points[index + 1]!, vertical)
  }
  return path
}

/**
 * Builds a closed SVG path tracing `uppers` forward and `lowers` backward to
 * shade a ±1 SE ribbon band.
 */
export const bandPath = (uppers: readonly Coord[], lowers: readonly Coord[], vertical: boolean): string => {
  if (uppers.length === 0 || lowers.length === 0) return ''
  const reversed = lowers.toReversed()
  let back       = ` L${reversed[0]!.x.toFixed(1)},${reversed[0]!.y.toFixed(1)}`
  for (let index = 0; index < reversed.length - 1; index += 1) {
    back += segment(reversed[index]!, reversed[index + 1]!, vertical)
  }
  return `${smoothPath(uppers, vertical)}${back} Z`
}

/**
 * Evaluates a horizontal midpoint-tangent cubic Bezier ribbon at horizontal
 * coordinate `x`, using four Newton steps to invert the cubic parameterization.
 */
export const sampleCurveY = (points: readonly Coord[], x: number): number => {
  if (points.length === 0) return 0
  if (x <= points[0]!.x) return points[0]!.y
  const last = points.at(-1)!
  if (x >= last.x) return last.y
  for (let index = 0; index < points.length - 1; index += 1) {
    const start = points[index]!
    const end   = points[index + 1]!
    if (x >= start.x && x <= end.x) {
      const target = (x - start.x) / Math.max(0.001, end.x - start.x)
      let t        = target
      for (let step = 0; step < 4; step += 1) {
        const inv   = 1 - t
        const xAt   = 3 * inv * inv * t * 0.5 + 3 * inv * t * t * 0.5 + t * t * t
        const slope = 1.5 * (inv * inv - 2 * inv * t) + 1.5 * (2 * inv * t - t * t) + 3 * t * t
        t           = Math.min(1, Math.max(0, t - (xAt - target) / Math.max(0.05, slope)))
      }
      const inv = 1 - t
      return (inv * inv * inv + 3 * inv * inv * t) * start.y + (3 * inv * t * t + t * t * t) * end.y
    }
  }
  return last.y
}
