// @vitest-environment happy-dom
import { describe, expect, it, vi } from 'vitest'

import { Tones } from '../../../../docs/.vitepress/lib/canvas/tones.ts'
import { Lookout, type Readout, VIEW } from '../../../../docs/.vitepress/lib/lookout/drawing.ts'
import type { Playing } from '../../../../docs/.vitepress/lib/lookout/flight.ts'
import { browser } from '../../common/browser.ts'
import { geometry } from '../../common/front.ts'
import { readouts } from '../../common/lookout.ts'

/**
 * A flight of the drones standing still at `positions`, groups of them
 * reaching `reach` meters, its clock moved on by `play`.
 */
function standing(positions: number[], reach = 45): Playing {
  const flight = {
    count: positions.length / 3,
    hearth: 1000,
    play: (dt: number) => {
      flight.seconds += dt
    },
    positions,
    reach,
    seconds: 0,
    velocities: positions.map((_, at) => Number(at % 3 === 0))
  }
  return flight
}

/**
 * Reads what `readout` holds, by name.
 */
const read = (readout: Readout): Record<string, string | null> =>
  Object.fromEntries(Object.entries(readout).map(([name, box]) => [name, box.textContent]))

/**
 * A drawing 1,100 pixels across and 682 down, where a meter spans half a pixel
 * and the hearth sits at 550 across and 658 down, already at rest.
 */
const DRAWN = geometry({ h: 682, still: true, w: 1100 })

/**
 * The same drawing while its motion runs.
 */
const MOVING = { ...DRAWN, still: false }

/**
 * Paints `lookout` over `g` on a stand-in browser, returning where it put each
 * bird and how many curves of the flame's licks it drew.
 */
function painted(lookout: Lookout, marks: ReturnType<typeof traced>, g = DRAWN): { birds: number[][]; curves: number } {
  const stand = browser()
  marks.bird.mockClear()
  lookout.paint(document.createElement('canvas').getContext('2d')!, g, 1)
  return {
    birds: marks.bird.mock.calls.map(([, , , x, y]) => [x as number, y as number]),
    curves: stand.context['bezierCurveTo']?.mock.calls.length ?? 0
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
function grouped(reach: number): string | null {
  const readout = readouts()
  new Lookout(standing([0, 0, 100, 45.5, 0, 100], reach), readout, new Tones(), traced()).fit({ h: 200, w: 400 })
  return readout.groups.textContent
}

/**
 * Fits a Lookout of `flight` to `DRAWN`, with the readout it writes into and
 * the birds it draws with.
 */
function fitted(flight: Playing): { lookout: Lookout; marks: ReturnType<typeof traced>; readout: Readout } {
  const marks = traced()
  const readout = readouts()
  const lookout = new Lookout(flight, readout, new Tones(), marks)
  lookout.fit(DRAWN)
  return { lookout, marks, readout }
}

describe('Lookout', () => {
  it('groups the drones within the reach the flight sets and splits those beyond it', () => {
    expect([45, 46].map(reach => grouped(reach))).toEqual(['2', '1'])
  })

  it('counts the groups of a flight of another size and reach played in its place', () => {
    const { lookout, readout } = fitted(standing([0, 0, 100, 500, 0, 100, 1000, 0, 100]))
    lookout.play(standing([0, 0, 100, 10, 0, 100, 20, 0, 100, 30, 0, 100, 900, 0, 100], 870))
    expect(readout.groups.textContent).toBe('1')
  })

  it('reads the drone count, the time, the polarization, and the groups on its fit', () => {
    const { readout } = fitted(standing([0, 0, 100, 10, 0, 100, 500, 0, 100]))
    expect(read(readout)).toEqual({ drones: '3', groups: '2', polarization: '1.00', time: '0.0 s' })
  })

  it('reads again only once the seconds between two readings pass', () => {
    const { lookout, readout } = fitted(standing([0, 0, 100]))
    lookout.step(VIEW.read / 2)
    expect(readout.time.textContent).toBe('0.1 s')
    lookout.step(VIEW.read / 4)
    expect(readout.time.textContent).toBe('0.1 s')
    lookout.step(VIEW.read)
    expect(readout.time.textContent).toBe('0.4 s')
  })
})

describe('Lookout’s view', () => {
  it('draws every drone as one bird, east of the hearth across and height up', () => {
    const { lookout, marks } = fitted(standing([1000, 0, 0, 1100, 0, 200]))
    expect(painted(lookout, marks).birds).toEqual([
      [550, 658],
      [600, 558]
    ])
  })

  it('holds its view on the hearth while the flock moves and another flight plays', () => {
    const at = [1000, 0, 200]
    const flight = standing(at)
    const { lookout, marks } = fitted(flight)
    at[0] = 1400
    lookout.step(0.1)
    expect(painted(lookout, marks).birds).toEqual([[750, 558]])
    lookout.play(standing([600, 0, 200]))
    expect(painted(lookout, marks).birds).toEqual([[350, 558]])
  })
})

describe('Lookout’s flame', () => {
  it('draws the flame only while a fire is set, at once where the page holds still', () => {
    const { lookout, marks } = fitted(standing([1000, 0, 200]))
    const drawn = [false, true, false].map(lit => {
      lookout.lit = lit
      return painted(lookout, marks).curves > 0
    })
    expect(drawn).toEqual([false, true, false])
  })

  it('raises the flame on the frames after a fire is set where the page moves', () => {
    const { lookout, marks } = fitted(standing([1000, 0, 200]))
    lookout.lit = true
    expect(painted(lookout, marks, MOVING).curves).toBe(0)
    lookout.step(0.1)
    expect(painted(lookout, marks, MOVING).curves).toBeGreaterThan(0)
  })

  it.each([
    { drawn: false, lit: false },
    { drawn: true, lit: true }
  ])('holds a fire set to $lit on a still page once its motion runs again', ({ drawn, lit }) => {
    const { lookout, marks } = fitted(standing([1000, 0, 200]))
    lookout.lit = !lit
    lookout.step(1)
    lookout.lit = lit
    painted(lookout, marks)
    expect(painted(lookout, marks, MOVING).curves > 0).toBe(drawn)
  })

  it.each([
    { drawn: true, halvings: 7 },
    { drawn: false, halvings: 8 }
  ])('puts a falling flame out under its faintest strength, $halvings halvings on', ({ drawn, halvings }) => {
    const { lookout, marks } = fitted(standing([1000, 0, 200]))
    lookout.lit = true
    lookout.step(1)
    lookout.lit = false
    for (let k = 0; k < halvings; k++) lookout.step(0.5 / VIEW.ease)
    expect(painted(lookout, marks, MOVING).curves > 0).toBe(drawn)
  })
})
