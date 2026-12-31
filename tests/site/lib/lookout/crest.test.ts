import { describe, expect, it } from 'vitest'

import { PLUME, type Plume } from '../../../../docs/.vitepress/lib/lookout/blaze.ts'
import { SHAPE, crest, dragged, held, leaned } from '../../../../docs/.vitepress/lib/lookout/crest.ts'

/**
 * A view whose hearth stands 550 pixels across and 658 down, a meter spanning
 * half a pixel.
 */
const VIEW = { ox: 550, oy: 658, scale: 0.5 } as const

describe('crest', () => {
  it('stands straight over the hearth, the plume’s height up, where the plume leans no way', () => {
    expect(crest({ ...PLUME, height_m: 800, lean_deg: 0 }, VIEW)).toEqual({ x: 550, y: 258 })
  })

  it.each([
    { lean_deg: 45, side: 'east', x: 990 },
    { lean_deg: -45, side: 'west', x: 110 }
  ])('stands $side of the hearth by 1.1 of the height at a lean of $lean_deg degrees', ({ lean_deg, x }) => {
    expect(crest({ ...PLUME, height_m: 800, lean_deg }, VIEW).x).toBeCloseTo(x, 9)
  })
})

describe('dragged', () => {
  it.each([
    { height_m: 935, lean_deg: 10 },
    { height_m: 400, lean_deg: -27 },
    { height_m: SHAPE.height_m.max, lean_deg: SHAPE.lean_deg.max }
  ])('finds a plume $height_m meters high leaning $lean_deg degrees again from its crest', shape => {
    const plume = { ...PLUME, ...shape }
    const { x, y } = crest(plume, VIEW)
    expect(dragged(PLUME, VIEW, x, y)).toEqual(plume)
  })

  it.each([
    { bound: 'tallest', height_m: SHAPE.height_m.max, y: -400 },
    { bound: 'shortest', height_m: SHAPE.height_m.min, y: 900 }
  ])('holds a crest dragged past the plane to the $bound plume', ({ height_m, y }) => {
    expect(dragged(PLUME, VIEW, 550, y).height_m).toBe(height_m)
  })

  it.each([
    { lean_deg: SHAPE.lean_deg.max, side: 'east', x: 1100 },
    { lean_deg: SHAPE.lean_deg.min, side: 'west', x: 0 }
  ])('holds a crest dragged to the plane’s $side edge to the widest lean', ({ lean_deg, x }) => {
    expect(dragged(PLUME, VIEW, x, 458).lean_deg).toBe(lean_deg)
  })

  it.each([
    { edge: 'top', height_m: SHAPE.height_m.max, lean_deg: 9, x: 650, y: -400 },
    { edge: 'bottom', height_m: SHAPE.height_m.min, lean_deg: 24, x: 600, y: 900 }
  ])('leans a crest dragged past the plane’s $edge by the height it is held to', ({ height_m, lean_deg, x, y }) => {
    expect(dragged(PLUME, VIEW, x, y)).toEqual({ ...PLUME, height_m, lean_deg })
  })

  it('keeps the breadth the plume held', () => {
    expect(dragged({ ...PLUME, breadth_m: 445 }, VIEW, 600, 300).breadth_m).toBe(445)
  })
})

describe('SHAPE', () => {
  it('keeps the crest of the tallest plume at its widest lean on the plane', () => {
    const tallest = { ...PLUME, height_m: SHAPE.height_m.max, lean_deg: SHAPE.lean_deg.max }
    expect(crest(tallest, VIEW).x).toBeLessThan(VIEW.ox * 2)
  })

  it.for(Object.entries(PLUME) as [keyof Plume, number][])(
    'holds the %s of the plume a fire opens in, at %s',
    ([measure, value]) => {
      expect(held(measure, value)).toBe(value)
    }
  )
})

describe('held', () => {
  it.each([
    { measure: 'height_m', set: 932.6, value: 935 },
    { measure: 'breadth_m', set: 9, value: SHAPE.breadth_m.min },
    { measure: 'lean_deg', set: 10.4, value: 10 },
    { measure: 'lean_deg', set: -90, value: SHAPE.lean_deg.min }
  ] as const)('holds $measure set to $set at $value', ({ measure, set, value }) => {
    expect(held(measure, set)).toBe(value)
  })
})

describe('leaned', () => {
  it.each([
    { degrees: 10, text: '+10°' },
    { degrees: -10, text: '−10°' },
    { degrees: 0, text: '0°' }
  ])('writes a lean of $degrees degrees as “$text”', ({ degrees, text }) => {
    expect(leaned(degrees)).toBe(text)
  })
})
