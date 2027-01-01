import { describe, expect, it } from 'vitest'

import {
  type Column,
  type Plume,
  PLUME,
  SHAPE,
  breadthAt,
  dragged,
  excess,
  held,
  leaned,
  released,
  shaped
} from '../../../../docs/.vitepress/lib/lookout/crest.ts'

/**
 * A view whose sky runs 1,000 pixels across from 50 and 600 pixels down from
 * 50 to the ground line, the hearth under its middle and a meter spanning half
 * a pixel.
 */
const VIEW = { left: 50, ox: 550, oy: 650, right: 1050, scale: 0.5, top: 50 } as const

/**
 * Builds what matches `plume` to within rounding, measure by measure.
 */
const near = (plume: Plume): unknown =>
  Object.fromEntries(Object.entries(plume).map(([measure, value]) => [measure, expect.closeTo(value, 12)]))

describe('the plume temperature', () => {
  const upright = shaped({ ...PLUME, across: 0.5 }, VIEW)

  it('inverts the plume relation for a one-kelvin rise at its stated height', () => {
    const kW = released(upright.height_m) * 1000
    expect((21.6 * kW ** (2 / 3)) / upright.height_m ** (5 / 3)).toBeCloseTo(1, 10)
  })

  it.each([
    { height: 0, kelvin: 797, region: 'flame' },
    { height: 0.1, kelvin: 629, region: 'intermittent flame' },
    { height: 1, kelvin: 21.6, region: 'plume' }
  ])('reads McCaffrey’s $region at scaled height $height', ({ height, kelvin }) => {
    const z = height * (1000 * released(upright.height_m)) ** 0.4
    expect(excess(upright, VIEW.scale, 0, 0, z)).toBeCloseTo(kelvin, 8)
  })

  it('halves the rise at the drawn radius and warms the same point as the plume broadens', () => {
    const height = upright.height_m
    const radius = breadthAt(upright, height * VIEW.scale) / VIEW.scale
    const broad = shaped({ ...PLUME, across: 0.5, breadth: 1.5 }, VIEW)
    expect(excess(upright, VIEW.scale, 0, radius, height)).toBeCloseTo(0.5, 9)
    expect(excess(broad, VIEW.scale, 0, radius, height)).toBeGreaterThan(0.5)
  })

  it('moves the warm side east with the lean', () => {
    const east = shaped(PLUME, VIEW)
    expect(excess(east, VIEW.scale, 150, 0, 500)).toBeGreaterThan(excess(east, VIEW.scale, -150, 0, 500))
  })
})

describe('shaped', () => {
  it('stands the diamond at its shares of the sky', () => {
    const { x, y } = shaped(PLUME, VIEW)
    expect([x, y]).toEqual([650, expect.closeTo(254, 9)])
  })

  it('raises the plume 1.04 times as high as its diamond stands, read in meters', () => {
    expect(shaped(PLUME, VIEW)).toMatchObject({ height_m: 824, high: expect.closeTo(411.84, 9) as unknown })
  })

  it('reads twice the meters under the same diamond where a meter spans half the pixels', () => {
    const [close, far] = [VIEW, { ...VIEW, scale: 0.25 }].map(view => shaped(PLUME, view)) as [Column, Column]
    expect([far.x, far.y, far.high]).toEqual([close.x, close.y, close.high])
    expect([close.height_m, far.height_m, close.breadth_m, far.breadth_m]).toEqual([824, 1647, 356, 712])
  })

  it.each([
    { across: 0.6, lean_deg: 10, side: 'east of' },
    { across: 0.4, lean_deg: -10, side: 'west of' },
    { across: 0.5, lean_deg: 0, side: 'over' }
  ])('leans the plume $lean_deg degrees under a diamond $side the hearth', ({ across, lean_deg }) => {
    expect(shaped({ ...PLUME, across }, VIEW).lean_deg).toBe(lean_deg)
  })

  it('holds the lean of a short plume under a diamond far east to its widest', () => {
    expect(shaped({ across: 0.92, breadth: 1, down: 0.88 }, VIEW)).toMatchObject({ lean_deg: 37, slope: 0.76 })
  })

  it.each([
    { broader: { across: 0.8 }, how: 'its diamond stands farther east' },
    { broader: { breadth: 1.5 }, how: 'its breadth is set half again as broad' }
  ])('broadens the plume from 356 to 534 meters where $how', ({ broader }) => {
    expect([PLUME, { ...PLUME, ...broader }].map(plume => shaped(plume, VIEW).breadth_m)).toEqual([356, 534])
  })

  it('burns a taller and broader plume harder', () => {
    const [low, high] = [{ ...PLUME, down: 0.8 }, PLUME].map(plume => shaped(plume, VIEW).burn)
    expect(high).toBeGreaterThan(low!)
  })
})

describe('breadthAt', () => {
  it.each([
    { half: 10, rise: 0, where: 'at the hearth' },
    { half: 11.8, rise: 100 / 2.2, where: 'where it swells most' }
  ])('reads a half-width of $half pixels $where', ({ half, rise }) => {
    expect(breadthAt({ flare: 0, foot: 10, high: 100 }, rise)).toBeCloseTo(half, 9)
  })

  it('gains the flare for each pixel of rise', () => {
    expect(breadthAt({ flare: 0.5, foot: 0, high: 1e9 }, 40)).toBeCloseTo(20, 4)
  })
})

describe('dragged', () => {
  it.each([PLUME, { across: 0.38, breadth: 0.7, down: 0.3 }, { across: SHAPE.across.max, breadth: 1, down: 0.5 }])(
    'finds the plume %o again from where its diamond stands',
    plume => {
      const { x, y } = shaped(plume, VIEW)
      expect(dragged({ ...PLUME, breadth: plume.breadth }, VIEW, x, y)).toEqual(near(plume))
    }
  )

  it.each([
    { bound: SHAPE.across.min, edge: 'west edge', measure: 'across', x: -400, y: 300 },
    { bound: SHAPE.across.max, edge: 'east edge', measure: 'across', x: 2000, y: 300 },
    { bound: SHAPE.down.min, edge: 'top', measure: 'down', x: 550, y: -400 },
    { bound: SHAPE.down.max, edge: 'ground', measure: 'down', x: 550, y: 900 }
  ] as const)('holds a diamond dragged past the sky’s $edge to $bound', ({ bound, measure, x, y }) => {
    expect(dragged(PLUME, VIEW, x, y)[measure]).toBe(bound)
  })

  it('keeps the breadth the plume was set to', () => {
    expect(dragged({ ...PLUME, breadth: 1.5 }, VIEW, 600, 300).breadth).toBe(1.5)
  })
})

describe('SHAPE', () => {
  it.for(Object.entries(PLUME) as [keyof Plume, number][])(
    'holds the %s of the plume a fire opens in, at %s',
    ([measure, value]) => {
      expect(held(measure, value)).toBe(value)
    }
  )
})

describe('held', () => {
  it.each([
    { measure: 'across', set: 0.5, value: 0.5 },
    { measure: 'across', set: 2, value: SHAPE.across.max },
    { measure: 'down', set: -1, value: SHAPE.down.min },
    { measure: 'breadth', set: 0.1, value: SHAPE.breadth.min }
  ] as const)('holds $measure set to $set at $value', ({ measure, set, value }) => {
    expect(held(measure, set)).toBe(value)
  })
})

describe('leaned', () => {
  it.each([
    { degrees: 10, text: '+10°', upright: '' },
    { degrees: -10, text: '−10°', upright: '' },
    { degrees: 0, text: '0°', upright: '' },
    { degrees: 0, text: '+0°', upright: '+' }
  ])('writes $degrees degrees as “$text”, upright signed “$upright”', ({ degrees, text, upright }) => {
    expect(leaned(degrees, upright)).toBe(text)
  })
})
