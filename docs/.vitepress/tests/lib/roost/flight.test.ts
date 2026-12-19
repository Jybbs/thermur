import { describe, expect, it } from 'vitest'

import { Flight, PLAN, flight } from '../../../lib/roost/flight.ts'

/**
 * Reads the distance between two places.
 */
const apart = (a: number[], b: number[]): number => Math.hypot(a[0]! - b[0]!, a[1]! - b[1]!, a[2]! - b[2]!)

/**
 * Reads the mean, over the drones of frame `frame`, of the distance from each
 * to its nearest neighbor.
 */
function nearestMean(places: Float32Array, count: number, frame: number): number {
  const at   = (index: number): number[] => Array.from(places.subarray((frame * count + index) * 3, (frame * count + index) * 3 + 3))
  const near = (index: number): number => Array.from({ length: count }, (_, other) => apart(at(index), at(other))).toSorted((a, b) => a - b)[1]!
  return Array.from({ length: count }, (_, index) => near(index)).reduce((sum, d) => sum + d, 0) / count
}

describe('Flight', () => {
  const flown = new Flight()
  flown.fly(10)

  it('keeps each frame it has flown, the launch at frame 0', () => {
    expect(flown.polarization[10]).toBeGreaterThan(0)
    expect(flown.polarization[11]).toBe(0)
    expect(flown.places[flown.count * 3 * 10 + 2]).toBeGreaterThan(0)
  })

  it('keeps the lowest and highest height around the mean', () => {
    expect(flown.low[10]!).toBeLessThanOrEqual(flown.height[10]!)
    expect(flown.high[10]!).toBeGreaterThanOrEqual(flown.height[10]!)
  })

  it('settles the followed place onto the ringed drone', () => {
    const at = flown.led * 3
    expect(Math.abs(flown.followed[0]! - flown.places[at]!)).toBeLessThan(1e-3)
  })

  it('launches the flock nearly aligned, its polarization above nine tenths', () => {
    expect(flown.polarization[0]).toBeGreaterThan(0.9)
  })

  it('keeps polarization a share of one and spacing within a roost’s width', () => {
    expect(flown.polarization[10]).toBeLessThanOrEqual(1)
    expect(flown.spacing[10]).toBeGreaterThan(0)
    expect(flown.spacing[10]).toBeLessThan(100)
  })

  it('lets the followed place trail the drone it follows', () => {
    const at = flown.count * 3 * 10 + flown.led * 3
    expect(Math.hypot(flown.followed[20]! - flown.places[at]!, flown.followed[21]! - flown.places[at + 1]!)).toBeGreaterThan(0)
  })

  it('flies no frame twice', () => {
    const before = flown.polarization[10]
    flown.fly(5)
    flown.fly(10)
    expect(flown.polarization[10]).toBe(before)
  })

  it('flies up to the still moment, handing the thread back as it goes', async () => {
    const ready = new Flight()
    await ready.ready(1)
    expect(ready.polarization[PLAN.hz]).toBeGreaterThan(0)
    expect(ready.polarization[PLAN.hz + 2]).toBe(0)
  })
})

describe('flight', () => {
  it('is the one flight, however often it is read', () => {
    expect(flight()).toBe(flight())
  })
})

describe('spacing', () => {
  it('keeps the mean distance from each drone to its nearest', () => {
    const flown = new Flight()
    flown.fly(10)
    expect(flown.spacing[10]).toBeCloseTo(nearestMean(flown.places, flown.count, 10), 2)
  })
})
