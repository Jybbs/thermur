import { describe, expect, it } from 'vitest'

import { frameAt, pulseProfile }                                 from '../../../../docs/.vitepress/lib/escape/data.ts'
import { DRONE_COUNT, DURATION_S, INITIAL_TIME_S, SPEEDS, SWEEP, rowFor } from '../../../../docs/.vitepress/lib/escape/sweep.ts'

describe('escape simulation data', () => {
  it('lists five approach speeds and a matching sweep row for each', () => {
    expect(SPEEDS).toEqual([0.5, 1, 2, 4, 8])
    expect(SWEEP).toHaveLength(SPEEDS.length)
    for (const speed of SPEEDS) {
      const row = rowFor(speed)
      expect(row.speedMs).toBe(speed)
      expect(row.fireHeatK).toBeLessThan(row.controlHeatK)
      expect(row.fireRadiusM).toBeGreaterThan(row.controlRadiusM)
      expect(row.firePol).toBeGreaterThan(row.controlPol)
    }
  })

  it('evaluates deterministic frames clamped to the run duration', () => {
    const first  = frameAt(INITIAL_TIME_S, 1.0)
    const repeat = frameAt(INITIAL_TIME_S, 1.0)
    expect(first).toEqual(repeat)
    expect(first.drones).toHaveLength(DRONE_COUNT)
    expect(first.fireRadiusM).toBeGreaterThan(first.ctrlRadiusM)
    expect(first.escapeCount).toBeGreaterThan(0)
    expect(first.edges.length).toBeGreaterThan(0)

    expect(frameAt(-5, 1.0).t).toBe(0)
    expect(frameAt(DURATION_S + 20, 1.0).t).toBe(DURATION_S)
  })

  it('tracks the four-state Markov alarm cycle across the firing wave', () => {
    const early = frameAt(0.5, 1.0)
    const mid   = frameAt(10.0, 1.0)
    const late  = frameAt(DURATION_S, 1.0)

    expect(early.drones.every(drone => drone.state === 0)).toBe(true)
    expect(mid.drones.some(drone => drone.state === 2)).toBe(true)
    expect(late.drones.some(drone => drone.state === 3)).toBe(true)
  })

  it('samples a bounded pulse profile spanning 0 to 26 seconds', () => {
    const samples = pulseProfile(2.0, 40)
    const values  = samples.map(sample => sample.v)
    expect(samples).toHaveLength(40)
    expect(samples[0]!.t).toBe(0)
    expect(samples.at(-1)!.t).toBe(DURATION_S)
    expect(Math.max(...values)).toBeGreaterThan(0.2)
    expect(Math.min(...values)).toBeGreaterThanOrEqual(0)
    expect(Math.max(...values)).toBeLessThanOrEqual(1)
  })
})
