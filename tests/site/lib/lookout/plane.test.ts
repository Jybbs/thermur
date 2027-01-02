// @vitest-environment happy-dom
import { describe, expect, it } from 'vitest'

import { Tones } from '../../../../docs/.vitepress/lib/canvas/tones.ts'
import { FLIGHT } from '../../../../docs/.vitepress/lib/front/flock.ts'
import { DRONES } from '../../../../docs/.vitepress/lib/lookout/flocks.ts'
import { Plane } from '../../../../docs/.vitepress/lib/lookout/plane.ts'
import model from '../../../../docs/.vitepress/lib/rendered/composite.json' with { type: 'json' }
import { type Browser, browser } from '../../common/browser.ts'

/**
 * Paints the plane of a drawing `h` by `w` on a stand-in browser, under a
 * plume's `crest` where one is given, returning the stand-ins.
 */
function painted(h: number, w: number, crest?: { x: number; y: number }): Browser {
  const stand = browser()
  new Plane(h, w).paint(document.createElement('canvas').getContext('2d')!, 'light', new Tones(), crest)
  return stand
}

/**
 * Paints the plane of a drawing `h` by `w` on a stand-in browser, under a
 * plume's `crest` where one is given, returning every text it wrote.
 */
const written = (h: number, w: number, crest?: { x: number; y: number }): string[] =>
  (painted(h, w, crest).context['fillText']?.mock.calls ?? []).map(([text]) => String(text))

/**
 * Counts the lines a plane 520 by 836 paints under a plume's `crest` where one
 * is given.
 */
const ticks = (crest?: { x: number; y: number }): number =>
  painted(520, 836, crest).context['lineTo']!.mock.calls.length

/**
 * Draws the guide of a plane `h` by `w` to a crest 700 pixels across and 300
 * down at `strength` on a stand-in browser, returning the stand-ins.
 */
function guided(h: number, w: number, strength: number): Browser {
  const stand = browser()
  new Plane(h, w).guide(stand.pen, 'light', strength, 700, 300)
  return stand
}

describe('Plane', () => {
  it.each([
    { count: DRONES.start, drawn: 7, h: 682, w: 1100 },
    { count: DRONES.min, drawn: 7, h: 682, w: 1100 },
    { count: DRONES.start, drawn: 5.2, h: 520, w: 836 },
    { count: DRONES.start, drawn: 3, h: 682, w: 440 },
    { count: DRONES.start * 8, drawn: 3.5, h: 682, w: 1100 },
    { count: DRONES.value, drawn: 3.5, h: 520, w: 836 }
  ])('draws the launch spacing $drawn pixels long for $count drones, $w by $h', ({ count, drawn, h, w }) => {
    const plane = new Plane(h, w, count)
    expect([plane.ox, plane.oy]).toEqual([w / 2, h - 24])
    expect(plane.scale).toBeCloseTo(drawn / model.plan.spacing_m, 12)
  })

  it.each([
    { h: 520, left: 26, top: 22, w: 836 },
    { h: 300, left: 18, top: 16.5, w: 400 }
  ])('keeps a sky $left pixels in from each side and $top down, $w by $h', ({ h, left, top, w }) => {
    const plane = new Plane(h, w)
    const sky = [left, w - left, top].map(at => expect.closeTo(at, 9) as unknown)
    expect([plane.left, plane.right, plane.top]).toEqual(sky)
  })

  it('names the hearth and the axes and marks the meters east, west, and up', () => {
    expect(written(682, 1100)).toEqual(
      expect.arrayContaining(['0,0 HEARTH', 'WIDTH / LEAN +X', '+Y HEIGHT', '−200m', '+200m', '+400m'])
    )
  })

  it.each([
    { count: DRONES.start, share: 1 },
    { count: DRONES.start * 8, share: 0.62 }
  ])('draws its birds at $share of the site’s lengths for $count drones', ({ count, share }) => {
    const lengths = FLIGHT.size.map(length => expect.closeTo(length * share, 9) as unknown)
    expect(new Plane(682, 1100, count).bird).toEqual(lengths)
  })

  it('paints nothing in a drawing with no room', () => {
    expect(written(0, 0)).toEqual([])
  })
})

describe('Plane’s roost', () => {
  it.each([
    { count: DRONES.start, h: 520, height: 752.02, radius: 904.62, w: 836 },
    { count: DRONES.value, h: 520, height: 1117.29, radius: 1344, w: 836 }
  ])(
    'stands the roost $height meters up on a disk of $radius for $count drones, $w by $h',
    ({ count, h, height, radius, w }) => {
      const { roost } = new Plane(h, w, count)
      expect(roost).toEqual({
        height_m: expect.closeTo(height, 2) as unknown,
        radius_m: expect.closeTo(radius, 2) as unknown
      })
    }
  )

  it('stands no roost in a drawing with no room', () => {
    expect(new Plane(0, 0).roost).toBeUndefined()
  })
})

describe('Plane’s meters', () => {
  it('writes the meters at the grid line nearest the hearth’s name, as at every one east and west of it', () => {
    expect(written(300, 600)).toEqual(expect.arrayContaining(['−200m', '+200m', '−400m', '+400m']))
  })

  it.each([
    { h: 292, kept: '+500m', left: '+200m', lines: 3, w: 358 },
    { h: 520, kept: '+200m', left: '+100m', lines: 5, w: 836 },
    { h: 682, kept: '+500m', left: '+200m', lines: 5, w: 600 }
  ])('steps its grid by round meters near $lines lines of its shorter span, $w by $h', ({ h, kept, left, w }) => {
    const texts = written(h, w)
    expect(texts).toContain(kept)
    expect(texts).not.toContain(left)
  })

  it.each([
    { h: 461, times: 1, under: 21 },
    { h: 457, times: 0, under: 17 }
  ])('writes its highest meters $times times where they stand $under pixels under the top', ({ h, times }) => {
    expect(written(h, 836).filter(text => text === '+1200m')).toHaveLength(times)
  })

  it.each([
    { crest: undefined, times: 2, why: 'with no plume standing' },
    { crest: { x: 496, y: 183 }, times: 1, why: 'under a crest beside the hearth’s vertical' },
    { crest: { x: 552, y: 183 }, times: 1, why: 'under a crest 134 pixels east of the hearth’s vertical' },
    { crest: { x: 553, y: 183 }, times: 2, why: 'under a crest 135 pixels east of the hearth’s vertical' },
    { crest: { x: 496, y: 204 }, times: 2, why: 'more than 54 pixels above a crest' },
    { crest: { x: 496, y: 119 }, times: 2, why: 'more than 30 pixels below a crest' }
  ])('writes the 1,000 meters up the hearth’s vertical $why', ({ crest, times }) => {
    expect(written(520, 836, crest).filter(text => text === '+1000m')).toHaveLength(times)
  })

  it('keeps the tick of the meters a crest covers', () => {
    expect(ticks({ x: 496, y: 183 })).toBe(ticks())
  })

  it.each([
    { align: 'left', at: 557, w: 1100, where: 'beside the hearth’s vertical' },
    { align: 'left', at: 277, w: 540, where: 'beside the hearth’s vertical' },
    { align: 'right', at: 529, w: 539, where: 'at its east edge' }
  ])('names the height axis $where in a drawing $w pixels across', ({ align, at, w }) => {
    const stand = painted(682, w)
    expect(stand.context['fillText']!.mock.calls).toContainEqual(['+Y HEIGHT', at, 10])
    expect(stand.wrote('textAlign').at(-1)).toBe(align)
  })
})

describe('Plane’s guide', () => {
  it('runs dashed from a crest down to the ground line and across to the hearth’s vertical, a dot where each lands', () => {
    const stand = guided(682, 1100, 1)
    expect(stand.context['moveTo']!.mock.calls[0]).toEqual([700, 658])
    expect(stand.context['lineTo']!.mock.calls).toEqual([
      [700, 300],
      [550, 300]
    ])
    expect(stand.context['setLineDash']!.mock.calls).toEqual([[[3, 4]], [[]]])
    expect(stand.context['arc']!.mock.calls).toEqual([
      [700, 658, 2.5, 0, Math.PI * 2],
      [550, 300, 2.5, 0, Math.PI * 2]
    ])
  })

  it('fades its lines and its dots with the flame’s strength', () => {
    expect(guided(682, 1100, 0.5).wrote('globalAlpha')).toEqual([0.21, 0.45])
  })

  it.each([
    { h: 682, strength: 0, w: 1100, why: 'at no strength' },
    { h: 0, strength: 1, w: 0, why: 'in a drawing with no room' }
  ])('draws nothing $why', ({ h, strength, w }) => {
    expect(guided(h, w, strength).context['lineTo']).toBeUndefined()
  })
})

describe('the plane of a flight flown elsewhere', () => {
  const own = new Plane(520, 836)

  it('stands the flight’s mean height where its own flight’s roost stands, in true meters', () => {
    const plane = new Plane(520, 836, DRONES.start, { across_m: 100, height_m: 150, top_m: 200 })
    expect(150 * plane.scale).toBeCloseTo(own.roost!.height_m * own.scale, 9)
    expect(plane.roost!.height_m).toBeCloseTo(150, 9)
  })

  it.each([
    { bound: 'farthest drone at the sky’s edge', extent: { across_m: 2000, height_m: 150, top_m: 200 } },
    { bound: 'highest drone at the sky’s top', extent: { across_m: 100, height_m: 150, top_m: 600 } }
  ])('holds more meters to keep the flight’s $bound', ({ extent }) => {
    const { left, oy, right, scale, top } = new Plane(520, 836, DRONES.start, extent)
    const reached = [(extent.across_m * scale) / ((right - left) / 2), (extent.top_m * scale) / (oy - top)]
    expect(Math.max(...reached)).toBeCloseTo(1, 9)
  })

  it('draws its birds no longer than the site’s, however few meters it holds', () => {
    expect(new Plane(520, 836, DRONES.start, { across_m: 10, height_m: 15, top_m: 20 }).bird).toEqual(FLIGHT.size)
  })

  it('keeps the scale its flock’s size sets where the flight holds no extent to fit', () => {
    expect(new Plane(520, 836, DRONES.start, { across_m: 0, height_m: 0, top_m: 0 }).scale).toBe(own.scale)
  })
})
