export type Point = readonly [number, number]
type Polygon = { maxX: number; maxY: number; minX: number; minY: number; points: Point[] }
type Pose = { at: number; deg: number; scale: number; x: number; y: number }

const TOLERANCE = 1e-6
const VIEW = { height: 232, width: 900 }
// The 2 px border in view box units at a phone's 358 px width, where it covers the most.
const STROKE = (2 * VIEW.width) / 358

export function bounded(points: Point[]): Polygon {
  const [xs, ys] = [points.map(([x]) => x), points.map(([, y]) => y)]
  return { maxX: Math.max(...xs), maxY: Math.max(...ys), minX: Math.min(...xs), minY: Math.min(...ys), points }
}

/**
 * Checks a bird outline between every pair of consecutive poses, including
 * each change in either the group's motion or the outline's scale.
 */
export function firstViolation(poses: Pose[], ring: Point[], fires: Polygon[]): string | undefined {
  const radius = Math.max(...ring.map(([x, y]) => Math.hypot(x, y)))
  for (let i = 1; i < poses.length; i += 1) {
    const hit = violation(poses[i - 1]!, poses[i]!, ring, radius, fires)
    if (hit !== undefined) return hit
  }
  return undefined
}

function inside(point: Point, ring: Point[]): boolean {
  const [px, py] = point
  let hit = false
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i, i += 1) {
    const [[xi, yi], [xj, yj]] = [ring[i]!, ring[j]!]
    if (yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi) + xi) hit = !hit
  }
  return hit
}

/**
 * Tests the midpoint polygon with room for every point to move by `pad`
 * along either axis. After checking containment, separate each pair of
 * edges on the coordinate axes or on either edge's normal.
 */
function overlaps(bird: Polygon, fire: Polygon, pad: number): boolean {
  if (bird.maxX + pad < fire.minX || bird.minX - pad > fire.maxX) return false
  if (bird.maxY + pad < fire.minY || bird.minY - pad > fire.maxY) return false
  if (inside(bird.points[0]!, fire.points) || inside(fire.points[0]!, bird.points)) return true
  return bird.points.some((a, i) => {
    const b = bird.points[(i + 1) % bird.points.length]!
    return fire.points.some((c, j) => {
      const d = fire.points[(j + 1) % fire.points.length]!
      for (const axis of [0, 1] as const) {
        if (Math.max(a[axis], b[axis]) + pad < Math.min(c[axis], d[axis])) return false
        if (Math.min(a[axis], b[axis]) - pad > Math.max(c[axis], d[axis])) return false
      }
      return !separates(a, b, c, d, pad) && !separates(c, d, a, b, pad)
    })
  })
}

function placed(pose: Pose, ring: Point[]): Polygon {
  const [cos, sin] = [Math.cos((pose.deg * Math.PI) / 180), Math.sin((pose.deg * Math.PI) / 180)]
  return bounded(
    ring.map(
      ([x, y]) => [pose.x + (x * cos - y * sin) * pose.scale, pose.y + (x * sin + y * cos) * pose.scale] as const
    )
  )
}

function separates(a: Point, b: Point, c: Point, d: Point, pad: number): boolean {
  const [nx, ny] = [a[1] - b[1], b[0] - a[0]]
  const margin = pad * (Math.abs(nx) + Math.abs(ny))
  const p = nx * (c[0] - a[0]) + ny * (c[1] - a[1])
  const q = nx * (d[0] - a[0]) + ny * (d[1] - a[1])
  return Math.min(p, q) > margin || Math.max(p, q) < -margin
}

/**
 * Between consecutive stops of both tracks, translation, angle, and scale
 * vary linearly. From the midpoint each varies by at most half its range.
 * Bound rotation by arc length at the midpoint scale, then add the radial
 * change in scale and the largest translation along either axis. Reject
 * any interval still in doubt at the spatial tolerance.
 */
function violation(a: Pose, b: Pose, ring: Point[], radius: number, fires: Polygon[]): string | undefined {
  const mid = {
    at: (a.at + b.at) / 2,
    deg: (a.deg + b.deg) / 2,
    scale: (a.scale + b.scale) / 2,
    x: (a.x + b.x) / 2,
    y: (a.y + b.y) / 2
  }
  const turn = Math.abs(((b.deg - a.deg) * Math.PI) / 180)
  const travel = Math.max(Math.abs(b.x - a.x), Math.abs(b.y - a.y))
  const pad = (travel + radius * (Math.abs(b.scale - a.scale) + Math.abs(mid.scale) * turn)) / 2 + 1e-9
  const bird = placed(mid, ring)
  const room = pad + STROKE
  const border =
    bird.minX <= room || bird.maxX >= VIEW.width - room || bird.minY <= room || bird.maxY >= VIEW.height - room
  if (!border && !fires.some(fire => overlaps(bird, fire, pad))) return undefined
  if (pad <= TOLERANCE || mid.at === a.at || mid.at === b.at) return `${mid.at}:${border ? 'border' : 'fire'}`
  return violation(a, mid, ring, radius, fires) ?? violation(mid, b, ring, radius, fires)
}
