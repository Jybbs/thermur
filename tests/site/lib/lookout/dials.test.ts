import { describe, expect, it } from 'vitest'

import { arc, point } from '../../../../docs/.vitepress/lib/lookout/dials.ts'

describe('point', () => {
  it.each([
    { deg: 0, way: 'east', xy: [60, 50] },
    { deg: 90, way: 'down', xy: [50, 60] },
    { deg: -90, way: 'up', xy: [50, 40] },
    { deg: -210, way: 'down and west', xy: [41.34, 55] }
  ])('stands $way of the center at $deg degrees, to the hundredth', ({ deg, xy }) => {
    expect(point(50, 50, 10, deg)).toEqual(xy)
  })
})

describe('arc', () => {
  it.each([
    { large: 0, span: 180 },
    { large: 1, span: 240 }
  ])('sweeps clockwise from its first angle, the long way round past half a turn, over $span degrees', row => {
    expect(arc(50, 50, 10, -210, -210 + row.span)).toBe(
      `M 41.34 55 A 10 10 0 ${row.large} 1 ${point(50, 50, 10, -210 + row.span).join(' ')}`
    )
  })
})
