// @vitest-environment happy-dom
import { describe, expect, it, vi } from 'vitest'

import { Tones } from '../../../../docs/.vitepress/lib/canvas/tones.ts'
import { seriesOf, shadeOf } from '../../../../docs/.vitepress/lib/identity.ts'
import { PLUME, shaped } from '../../../../docs/.vitepress/lib/lookout/crest.ts'
import { Lookout, type Reading, VIEW } from '../../../../docs/.vitepress/lib/lookout/drawing.ts'
import { type Playing, cast } from '../../../../docs/.vitepress/lib/lookout/flight.ts'
import { DRONES } from '../../../../docs/.vitepress/lib/lookout/flocks.ts'
import { type Browser, browser } from '../../common/browser.ts'
import { geometry } from '../../common/front.ts'
import { LOOK, logged, standing, viewed } from '../../common/lookout.ts'

/**
 * A drawing 1,100 pixels across and 682 down, already at rest.
 */
const DRAWN = geometry({ h: 682, still: true, w: 1100 })

/**
 * The plane `DRAWN` holds, where its hearth sits, and the pixels one meter
 * spans there.
 */
const PLANE = viewed(DRAWN)
const { ox, oy, scale } = PLANE

/**
 * Finds the pixels a drone `east_m` meters east of the hearth and `up_m`
 * meters high is drawn at in `DRAWN`.
 */
const at = (east_m: number, up_m: number): [number, number] => [ox + east_m * scale, oy - up_m * scale]

/**
 * The same drawing while its motion runs.
 */
const MOVING = { ...DRAWN, still: false }

/**
 * Three drones over the hearth, the first ranking the second, an empty place,
 * and the third.
 */
const RANKED = [1000, 0, 200, 1100, 0, 200, 1000, 0, 400]

/**
 * Paints `lookout` over `g` on a stand-in browser, returning where it put each
 * bird, how many curves of the flame's licks it drew, and the stand-ins it
 * drew on.
 */
function painted(
  lookout: Lookout,
  marks: ReturnType<typeof traced>,
  g = DRAWN
): { birds: number[][]; curves: number; stand: Browser } {
  const stand = browser()
  marks.bird.mockClear()
  lookout.paint(document.createElement('canvas').getContext('2d')!, g, 1)
  return {
    birds: marks.bird.mock.calls.map(([, , , x, y]) => [x as number, y as number]),
    curves: stand.context['bezierCurveTo']?.mock.calls.length ?? 0,
    stand
  }
}

/**
 * Stands in for the traced birds, recording each one drawn.
 */
const traced = () => ({ bird: vi.fn<(...drawn: unknown[]) => void>(), count: 3 })

/**
 * Fits a Lookout of `flight` to `DRAWN`, with the readings it reports and the
 * birds it draws with.
 */
function fitted(flight: Playing): { lookout: Lookout; marks: ReturnType<typeof traced>; readings: Reading[] } {
  const marks = traced()
  const { readings, report } = logged()
  const lookout = new Lookout(marks, flight, report, new Tones())
  lookout.fit(DRAWN)
  return { lookout, marks, readings }
}

/**
 * Reads where the lines `lookout` paints end, each the pixels across and down.
 */
const lines = (lookout: Lookout, marks: ReturnType<typeof traced>): unknown[][] =>
  painted(lookout, marks).stand.context['lineTo']!.mock.calls

describe('Lookout', () => {
  it.each([
    { groups: 2, reach: 45 },
    { groups: 1, reach: 46 }
  ])('counts $groups groups at a reach of $reach meters', ({ groups, reach }) => {
    expect(fitted(standing([0, 0, 100, 45.5, 0, 100], reach)).readings.at(-1)!.groups).toBe(groups)
  })

  it('counts the groups of a flight of another size and reach played in its place', () => {
    const { lookout, readings } = fitted(standing([0, 0, 100, 500, 0, 100, 1000, 0, 100]))
    lookout.play(standing([0, 0, 100, 10, 0, 100, 20, 0, 100, 30, 0, 100, 900, 0, 100], 870))
    expect(readings.at(-1)!.groups).toBe(1)
  })

  it('reads the groups, the polarization, the time, and the view on its fit', () => {
    const { readings } = fitted(standing([0, 0, 100, 10, 0, 100, 500, 0, 100]))
    const view = expect.objectContaining({ ox, oy, scale }) as unknown
    expect(readings).toMatchObject([{ groups: 2, polarization: 1, seconds: 0, view }])
  })

  it('reads again only once the seconds between two readings pass', () => {
    const { lookout, readings } = fitted(standing([0, 0, 100]))
    lookout.step(VIEW.read / 2)
    lookout.step(VIEW.read / 4)
    lookout.step(VIEW.read)
    expect(readings.map(({ seconds }) => seconds)).toEqual([0, VIEW.read / 2, VIEW.read * 1.75])
  })

  it('writes each reading over the one record it reports', () => {
    const report = vi.fn<(reading: Reading) => void>()
    const lookout = new Lookout(traced(), standing([0, 0, 100]), report, new Tones())
    lookout.fit(DRAWN)
    lookout.step(VIEW.read)
    expect(report).toHaveBeenCalledTimes(2)
    expect(report.mock.calls[1]![0]).toBe(report.mock.calls[0]![0])
  })

  it.each([1, 2, 4])('plays the flight %s times as fast as its own speed', pace => {
    const flight = standing([0, 0, 100])
    const { lookout } = fitted(flight)
    lookout.dress({ ...LOOK, pace })
    lookout.step(0.1)
    expect(flight.seconds).toBeCloseTo(0.1 * pace, 9)
  })
})

describe('Lookout’s view', () => {
  it('draws every drone as one bird, east of the hearth across and height up', () => {
    const { lookout, marks } = fitted(standing([1000, 0, 0, 1100, 0, 200]))
    expect(painted(lookout, marks).birds).toEqual([at(0, 0), at(100, 200)])
  })

  it('holds its view on the hearth while the flock moves and another flight plays', () => {
    const flown = [1000, 0, 200]
    const flight = standing(flown)
    const { lookout, marks } = fitted(flight)
    flown[0] = 1400
    lookout.step(0.1)
    expect(painted(lookout, marks).birds).toEqual([at(400, 200)])
    lookout.play(standing([600, 0, 200]))
    expect(painted(lookout, marks).birds).toEqual([at(-400, 200)])
  })
})

describe('Lookout’s birds', () => {
  it('samples the air in depth and colors only the heated drone, even while paused', () => {
    const { lookout, marks, readings } = fitted(standing([1000, 0, 100, 1000, 1000, 100]))
    lookout.dress({ ...LOOK, lit: true, plume: { ...PLUME, across: 0.5 } })
    painted(lookout, marks)
    const colors = marks.bird.mock.calls.map(drawn => drawn.at(-1))
    expect(readings.at(-1)!.heated).toBe(0.5)
    expect(colors[0]).not.toBe(colors[1])
    lookout.dress(LOOK)
    expect(readings.at(-1)).toMatchObject({ heat: 0, heated: 0, peak: 0 })
  })

  it('draws a clear twin first and measures the mean three-dimensional separation while both advance', () => {
    const clear = standing([1003, 4, 100, 1000, 0, 103])
    const flight = standing([1000, 0, 100, 1000, 0, 100])
    const { lookout, marks, readings } = fitted({ ...flight, clear })
    lookout.dress({ ...LOOK, twin: true })
    lookout.step(0.1)
    expect(clear.seconds).toBe(flight.seconds)
    expect(readings.at(-1)!.apart).toBe(4)
    expect(painted(lookout, marks).birds).toEqual([at(3, 100), at(0, 103), at(0, 100), at(0, 100)])
    lookout.dress(LOOK)
    expect(painted(lookout, marks).birds).toHaveLength(2)
  })

  it('draws each drone the bird cast for it, as long as its share of the plane’s two lengths', () => {
    const { lookout, marks } = fitted(standing([1000, 0, 100, 1010, 0, 100, 1020, 0, 100, 1030, 0, 100]))
    painted(lookout, marks)
    const { glyphs, lengths } = cast(4, marks.count)
    const [short, long] = PLANE.bird
    const drawn = Array.from(glyphs, (glyph, drone) => [short + (long - short) * lengths[drone]!, glyph])
    expect(marks.bird.mock.calls.map(([, , glyph, , , , length]) => [length, glyph])).toEqual(drawn)
  })

  it.each([
    { color: shadeOf('lead', 'light'), scheme: 'light' },
    { color: shadeOf('warning', 'dark'), scheme: 'dark' }
  ] as const)('draws a cresting drone in the zig’s color and the rest in ink, in $scheme', ({ color, scheme }) => {
    const flight = { ...standing([1000, 0, 100, 1010, 0, 100]), cresting: (drone: number) => drone === 1 }
    const { lookout, marks } = fitted(flight)
    painted(lookout, marks, { ...DRAWN, scheme })
    expect(marks.bird.mock.calls.map(drawn => drawn.at(-1))).toEqual([new Tones().ink(scheme, VIEW.ink), color])
  })
})

describe('Lookout’s meters', () => {
  it.each([
    { lit: false, times: 2, why: 'with no fire set' },
    { lit: true, times: 1, why: 'under the diamond of a set fire' }
  ])('writes the meters up the hearth’s vertical $why', ({ lit, times }) => {
    const { lookout, marks } = fitted(standing([1000, 0, 200]))
    const plume = { across: 0.5, breadth: 1, down: 1 - 400 / ((oy - PLANE.top) / scale) }
    lookout.dress({ ...LOOK, lit, plume })
    const texts = painted(lookout, marks).stand.context['fillText']!.mock.calls.map(([text]) => text)
    expect(texts.filter(text => text === '+400m')).toHaveLength(times)
  })
})

describe('Lookout’s flame', () => {
  it.each([
    { g: DRAWN, page: 'holds still' },
    { g: MOVING, page: 'moves' }
  ])('draws the flame only while a fire is set, at once where the page $page', ({ g }) => {
    const { lookout, marks } = fitted(standing([1000, 0, 200]))
    const drawn = [false, true, false].map(lit => {
      lookout.dress({ ...LOOK, lit })
      return painted(lookout, marks, g).curves > 0
    })
    expect(drawn).toEqual([false, true, false])
  })

  it('roots the line up the plume’s middle at the hearth and ends it over the diamond', () => {
    const { lookout, marks } = fitted(standing([1000, 0, 200]))
    lookout.dress({ ...LOOK, lit: true })
    const { high, y } = shaped(PLUME, PLANE)
    const { stand } = painted(lookout, marks)
    expect(stand.context['moveTo']!.mock.calls).toContainEqual([ox, oy])
    expect(stand.context['lineTo']!.mock.calls).toContainEqual([expect.any(Number), oy - high])
    expect(oy - high).toBeLessThan(y)
  })

  it.each([
    { lit: false, ovals: 1, what: 'the cold ash on its hearth' },
    { lit: true, ovals: 2, what: 'the flame’s two shells, with no ash' }
  ])('draws $what as its only ovals where a fire set is $lit', ({ lit, ovals }) => {
    const { lookout, marks } = fitted(standing([1000, 0, 200]))
    lookout.dress({ ...LOOK, lit })
    expect(painted(lookout, marks).stand.context['ellipse']!.mock.calls).toHaveLength(ovals)
  })
})

describe('Lookout’s guide', () => {
  it.each([
    { plume: PLUME, shape: 'a fire opens in' },
    { plume: { across: 0.3, breadth: 0.9, down: 0.2 }, shape: 'the bench set' }
  ])('guides the eye from the diamond of the plume $shape to each axis', ({ plume }) => {
    const { lookout, marks } = fitted(standing([1000, 0, 200]))
    lookout.dress({ ...LOOK, lit: true, plume })
    const { x, y } = shaped(plume, PLANE)
    expect(lines(lookout, marks)).toEqual(
      expect.arrayContaining([
        [x, y],
        [ox, y]
      ])
    )
  })

  it('guides the eye from where the diamond stands once the drawing is fitted to another size', () => {
    const { lookout, marks, readings } = fitted(standing([1000, 0, 200]))
    lookout.dress({ ...LOOK, lit: true })
    lookout.fit({ h: 341, w: 550 })
    const { x, y } = shaped(PLUME, readings.at(-1)!.view)
    expect(lines(lookout, marks)).toContainEqual([x, y])
  })
})

describe('Lookout’s plane', () => {
  it('holds twice the meters once a flock eight times the opening one plays, the hearth where it stood', () => {
    const { lookout, readings } = fitted(standing([1000, 0, 200]))
    lookout.play(standing(Array.from({ length: DRONES.start * 8 * 3 }, () => 0)))
    expect(readings.at(-1)!.view).toMatchObject({ ox, oy, scale: expect.closeTo(scale / 2, 12) as unknown })
  })

  it('stands the roost of a flight that takes one where its plane holds it, on its fit and as it plays', () => {
    const [first, next] = [vi.fn<NonNullable<Playing['roost']>>(), vi.fn<NonNullable<Playing['roost']>>()]
    const { lookout } = fitted({ ...standing([1000, 0, 200]), roost: first })
    lookout.play({ ...standing(Array.from({ length: DRONES.start * 8 * 3 }, () => 0)), roost: next })
    const { height_m, radius_m } = PLANE.roost!
    expect(first.mock.calls).toEqual([[height_m, radius_m]])
    expect(next.mock.calls).toEqual([[expect.closeTo(height_m * 2, 9), expect.closeTo(radius_m * 2, 9)]])
  })
})

describe('Lookout’s neighbor lines', () => {
  it('joins the first drone to each sender it ranks, skipping a place that holds none', () => {
    const { lookout, marks } = fitted(standing(RANKED, 45, [1, -1, 2]))
    const bare = lines(lookout, marks)
    lookout.dress({ ...LOOK, marked: true })
    const { stand } = painted(lookout, marks)
    expect(stand.context['lineTo']!.mock.calls.slice(bare.length)).toEqual([at(100, 200), at(0, 400)])
    expect(stand.context['arc']!.mock.calls).toContainEqual([...at(0, 200), VIEW.ring, 0, Math.PI * 2])
    expect(stand.wrote('strokeStyle')).toContain(seriesOf(1, DRAWN.scheme))
  })

  it('draws none over a flight that names no senders', () => {
    const { lookout, marks } = fitted(standing(RANKED))
    const bare = lines(lookout, marks)
    lookout.dress({ ...LOOK, marked: true })
    expect(lines(lookout, marks)).toEqual(bare)
  })
})
