/**
 * Draws the SVG path of the arc `r` from `cx` and `cy`, clockwise from the
 * angle `from` to the angle `to` in degrees.
 */
export const arc = (cx: number, cy: number, r: number, from: number, to: number): string => {
  const large = to - from > 180 ? 1 : 0
  return `M ${point(cx, cy, r, from).join(' ')} A ${r} ${r} 0 ${large} 1 ${point(cx, cy, r, to).join(' ')}`
}

/**
 * Finds the point `r` from `cx` and `cy` at `deg` degrees clockwise from east,
 * to the hundredth.
 */
export const point = (cx: number, cy: number, r: number, deg: number): [number, number] => {
  const turn = (deg * Math.PI) / 180
  return [Number((cx + r * Math.cos(turn)).toFixed(2)), Number((cy + r * Math.sin(turn)).toFixed(2))]
}
