import { describe, expect, it } from 'vitest'

import { excited, home } from '../../../../docs/.vitepress/lib/front/slots.ts'
import model from '../../../../docs/.vitepress/lib/rendered/composite.json' with { type: 'json' }

/**
 * Reads the roost acceleration for a drone at `position` commanding `velocity`.
 */
function at(
  position: [number, number, number],
  velocity: [number, number, number],
  radius = 1000,
  roost = model.roost,
  height = 150
): Float64Array {
  const into = new Float64Array(3)
  home(
    0,
    new Float64Array(velocity),
    into,
    { center_m: [1000, 1000], height_m: height, radius_m: radius },
    new Float64Array(position),
    roost
  )
  return into
}

/**
 * The roost's chiral orbital return outside its inner free disk and its pull
 * toward the band, as the package's `Home` sets them.
 */
describe('home', () => {
  it('leaves a drone horizontally free inside its inner free disk', () => {
    const into = at([1000, 1500, 150], [10, 0, 0])
    expect(into[0]).toBe(0)
    expect(into[1]).toBe(0)
  })

  it('banks a drone on a radial outward approach coherently counterclockwise', () => {
    const north = at([200, 1015, 150], [-10, 0, 0])
    const south = at([200, 985, 150], [-10, 0, 0])
    expect(north[1]).toBeLessThan(-0.5)
    expect(south[1]).toBeLessThan(-0.5)
    expect(north[1]).toBeCloseTo(south[1]!, 1)
  })

  it('exerts no lateral deflection on a drone already returning radially inward', () => {
    const into = at([2500, 1000, 150], [-10, 0, 0])
    expect(into[0]).toBeCloseTo(0, 9)
    expect(into[1]).toBeCloseTo(0, 9)
  })

  it('turns across the heading when the turning distance exceeds the disk radius', () => {
    const into = at([1000, 1060, 100], [60, 0, 0], 500, model.roost, 100)
    expect(into[0]).toBeCloseTo(0, 9)
    expect(into[1]).toBeCloseTo(-model.roost.bound_m_s2 / Math.sqrt(1.25), 9)
  })

  it.for([
    [100, 0],
    [102, 0],
    [98, 0],
    [106, -1],
    [94, 1]
  ] as const)('pulls a level drone at %d m back to the band by %d m/s²', ([height, expected]) => {
    const band = { ...model.roost, band_m: 4, stiffness_per_s2: 0.25 }
    expect(at([1000, 1000, height], [10, 0, 0], 1000, band, 100)[2]).toBeCloseTo(expected, 9)
  })
})

/**
 * The zig excitation probability capped at certainty and handling zero
 * zigging neighbors cleanly, matching the package's `branched`.
 */
describe('excited', () => {
  it('caps copying probability at certainty when branching exceeds neighbors', () => {
    const saturated = {
      ...model,
      noise: { ...model.noise, branching: model.plan.neighbors + 1 }
    }
    const forces = new Float64Array(3)
    const before = new Float64Array([10, 0, 0])
    const turns = new Float64Array(3)
    excited(forces, 0, before, 0.999999, saturated, -1, turns, 1)
    expect(forces[0]).toBeGreaterThan(0)
    expect(forces[1]).toBe(-1)
  })

  it('leaves a resting drone unexcited with zero zigging neighbors at saturated branching', () => {
    const saturated = {
      ...model,
      noise: { ...model.noise, branching: model.plan.neighbors + 1 }
    }
    const forces = new Float64Array(3)
    const before = new Float64Array([10, 0, 0])
    const turns = new Float64Array(3)
    excited(forces, 0, before, 0, saturated, 1, turns, 0)
    expect(forces[0]).toBe(0)
    expect(forces[1]).toBe(0)
  })
})
