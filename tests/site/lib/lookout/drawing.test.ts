// @vitest-environment happy-dom
import { describe, expect, it, vi } from 'vitest'

import { Tones }                       from '../../../../docs/.vitepress/lib/canvas/tones.ts'
import { Lookout, type Readout, VIEW } from '../../../../docs/.vitepress/lib/lookout/drawing.ts'
import type { Playing }                from '../../../../docs/.vitepress/lib/lookout/flight.ts'
import { geometry }                    from '../../common/front.ts'
import { readouts }                    from '../../common/lookout.ts'

/**
 * A flight of the drones standing still at `positions`, groups of them
 * reaching `reach` meters, its clock moved on by `play`.
 */
function standing(positions: number[], reach = 45): Playing {
  const flight = {
    count      : positions.length / 3,
    play       : (dt: number) => {
      flight.seconds += dt
    },
    positions,
    reach,
    seconds    : 0,
    velocities : positions.map((_, at) => Number(at % 3 === 0))
  }
  return flight
}

/**
 * Reads what `readout` holds, by name.
 */
const read = (readout: Readout): Record<string, string | null> =>
  Object.fromEntries(Object.entries(readout).map(([name, box]) => [name, box.textContent]))

/**
 * Paints `lookout` over a drawing 400 by 200 pixels, returning the middle of
 * each dot it drew.
 */
function painted(lookout: Lookout): [number, number][] {
  const dots: [number, number][] = []
  const ctx = {
    fillRect: vi.fn<(x: number, y: number) => void>((x, y) => {
      dots.push([x + VIEW.dot / 2, y + VIEW.dot / 2])
    })
  }
  lookout.paint(ctx as unknown as CanvasRenderingContext2D, geometry({ h: 200, w: 400 }))
  return dots
}

/**
 * Reads the groups two drones 45.5 meters apart split into where a group's
 * hops reach `reach` meters.
 */
function grouped(reach: number): string | null {
  const readout = readouts()
  new Lookout(standing([0, 0, 100, 45.5, 0, 100], reach), readout, new Tones()).fit({ h: 200, w: 400 })
  return readout.groups.textContent
}

/**
 * Fits a Lookout of `flight` to a drawing 400 by 200 pixels, with the readout
 * it writes into.
 */
function fitted(flight: Playing): { lookout: Lookout, readout: Readout } {
  const readout = readouts()
  const lookout = new Lookout(flight, readout, new Tones())
  lookout.fit({ h: 200, w: 400 })
  return { lookout, readout }
}

describe('Lookout', () => {
  it('groups the drones within the reach the flight sets and splits those beyond it', () => {
    expect([45, 46].map(reach => grouped(reach))).toEqual(['2', '1'])
  })

  it('counts the groups of a flight of another size and reach played in its place', () => {
    const { lookout, readout } = fitted(standing([0, 0, 100, 500, 0, 100, 1000, 0, 100]))
    lookout.play(standing([0, 0, 100, 10, 0, 100, 20, 0, 100, 30, 0, 100, 900, 0, 100], 870), { h: 200, w: 400 })
    expect(readout.groups.textContent).toBe('1')
  })

  it('reads the drone count, the time, the polarization, and the groups on its fit', () => {
    const { readout } = fitted(standing([0, 0, 100, 10, 0, 100, 500, 0, 100]))
    expect(read(readout)).toEqual({ drones: '3', groups: '2', polarization: '1.00', time: '0.0 s' })
  })

  it('draws every drone as one dot, east across and height up, the flock’s middle at the middle', () => {
    const { lookout } = fitted(standing([-10, 0, 90, 10, 0, 110]))
    const [low, high] = painted(lookout)
    expect(low![0] + high![0]).toBeCloseTo(400, 9)
    expect(low![1] + high![1]).toBeCloseTo(200, 9)
    expect(low![0]).toBeLessThan(high![0])
    expect(low![1]).toBeGreaterThan(high![1])
  })

  it('reads again only once the seconds between two readings pass', () => {
    const { lookout, readout } = fitted(standing([0, 0, 100]))
    const g = geometry({ h: 200, w: 400 })
    lookout.step(VIEW.read / 2, g)
    expect(readout.time.textContent).toBe('0.1 s')
    lookout.step(VIEW.read / 4, g)
    expect(readout.time.textContent).toBe('0.1 s')
    lookout.step(VIEW.read, g)
    expect(readout.time.textContent).toBe('0.4 s')
  })

  it('glides its view toward a flock that moved rather than jumping to it', () => {
    const east    = [0, 0, 100, 10, 0, 100]
    const flight  = standing(east)
    const { lookout } = fitted(flight)
    const before  = painted(lookout)[0]![0]
    east[0] = 100
    east[3] = 110
    lookout.step(0.1, geometry({ h: 200, w: 400 }))
    const after   = painted(lookout)[0]![0]
    expect(after).toBeGreaterThan(before)
    lookout.play(flight, { h: 200, w: 400 })
    expect(painted(lookout)[0]![0]).toBeCloseTo(before, 9)
  })
})
