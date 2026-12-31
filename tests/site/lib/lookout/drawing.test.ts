// @vitest-environment happy-dom
import { describe, expect, it, vi } from 'vitest'

import { Tones } from '../../../../docs/.vitepress/lib/canvas/tones.ts'
import { seriesOf } from '../../../../docs/.vitepress/lib/identity.ts'
import { PLUME, shaped } from '../../../../docs/.vitepress/lib/lookout/crest.ts'
import { Lookout, type Reading, VIEW } from '../../../../docs/.vitepress/lib/lookout/drawing.ts'
import type { Playing } from '../../../../docs/.vitepress/lib/lookout/flight.ts'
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
 * Reads the groups two drones 45.5 meters apart split into where a group's
 * hops reach `reach` meters.
 */
function grouped(reach: number): number {
  const { readings, report } = logged()
  new Lookout(traced(), standing([0, 0, 100, 45.5, 0, 100], reach), report, new Tones()).fit({ h: 200, w: 400 })
  return readings.at(-1)!.groups
}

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
  it('groups the drones within the reach the flight sets and splits those beyond it', () => {
    expect([45, 46].map(reach => grouped(reach))).toEqual([2, 1])
  })

  it('counts the groups of a flight of another size and reach played in its place', () => {
    const { lookout, readings } = fitted(standing([0, 0, 100, 500, 0, 100, 1000, 0, 100]))
    lookout.play(standing([0, 0, 100, 10, 0, 100, 20, 0, 100, 30, 0, 100, 900, 0, 100], 870))
    expect(readings.at(-1)!.groups).toBe(1)
  })

  it('reads the groups, the polarization, the time, and the view on its fit', () => {
    const { readings } = fitted(standing([0, 0, 100, 10, 0, 100, 500, 0, 100]))
    const view = expect.objectContaining({ ox, oy, scale }) as unknown
    expect(readings).toEqual([{ groups: 2, polarization: 1, seconds: 0, view }])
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

describe('Lookout’s flame', () => {
  it('draws the flame only while a fire is set, at once where the page holds still', () => {
    const { lookout, marks } = fitted(standing([1000, 0, 200]))
    const drawn = [false, true, false].map(lit => {
      lookout.dress({ ...LOOK, lit })
      return painted(lookout, marks).curves > 0
    })
    expect(drawn).toEqual([false, true, false])
  })

  it('raises the flame on the frames after a fire is set where the page moves', () => {
    const { lookout, marks } = fitted(standing([1000, 0, 200]))
    lookout.dress({ ...LOOK, lit: true })
    expect(painted(lookout, marks, MOVING).curves).toBe(0)
    lookout.step(0.1)
    expect(painted(lookout, marks, MOVING).curves).toBeGreaterThan(0)
  })

  it.each([
    { drawn: false, lit: false },
    { drawn: true, lit: true }
  ])('holds a fire set to $lit on a still page once its motion runs again', ({ drawn, lit }) => {
    const { lookout, marks } = fitted(standing([1000, 0, 200]))
    lookout.dress({ ...LOOK, lit: !lit })
    lookout.step(1)
    lookout.dress({ ...LOOK, lit })
    painted(lookout, marks)
    expect(painted(lookout, marks, MOVING).curves > 0).toBe(drawn)
  })

  it.each([
    { drawn: true, halvings: 7 },
    { drawn: false, halvings: 8 }
  ])('puts a falling flame out under its faintest strength, $halvings halvings on', ({ drawn, halvings }) => {
    const { lookout, marks } = fitted(standing([1000, 0, 200]))
    lookout.dress({ ...LOOK, lit: true })
    lookout.step(1)
    lookout.dress({ ...LOOK, lit: false })
    for (let k = 0; k < halvings; k++) lookout.step(0.5 / VIEW.ease)
    expect(painted(lookout, marks, MOVING).curves > 0).toBe(drawn)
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
