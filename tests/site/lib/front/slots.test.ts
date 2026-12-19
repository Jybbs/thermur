import { describe, expect, it } from 'vitest'

import { home } from '../../../../docs/.vitepress/lib/front/slots.ts'
import model    from '../../../../docs/.vitepress/lib/rendered/composite.json' with { type: 'json' }

/**
 * Reads the pull beyond the rim on the northeast diagonal for a drone
 * flying north at 6 m/s and east at `east` m/s.
 */
function diagonal(east: number): Float64Array {
  const into = new Float64Array(3)
  home(
    0,
    new Float64Array([east, 6, 0]),
    into,
    { center_m: [1000, 1000], height_m: 150, radius_m: 1000 },
    new Float64Array([1900, 1900, 150]),
    model.roost
  )
  return into
}

/**
 * The roost's turn inside the disk and its pull toward the band, as the
 * package's `Home` sets them.
 */
describe('home', () => {
  it('pulls a drone on a radial diagonal straight inward past the rim', () => {
    const into = diagonal(6)
    expect(into[0]).toBeCloseTo(-model.roost.bound_m_s2 / Math.SQRT2, 9)
    expect(into[1]).toBeCloseTo(-model.roost.bound_m_s2 / Math.SQRT2, 9)
  })

  it('keeps the pull inward when the course is almost radial', () => {
    const into = diagonal(6.000000000000003)
    expect(into[0]! + into[1]!).toBeLessThan(0)
  })

  it('turns at the bound when the turning distance exceeds the disk radius', () => {
    const into = new Float64Array(3)
    home(
      0,
      new Float64Array([60, 0, 0]),
      into,
      { center_m: [1000, 1000], height_m: 100, radius_m: 500 },
      new Float64Array([1000, 1060, 100]),
      model.roost
    )
    expect(into[1]).toBeCloseTo(-model.roost.bound_m_s2, 9)
  })

  it.for([[100, 0], [102, 0], [98, 0], [106, -1], [94, 1]] as const)(
    'pulls a level drone at %d m back to the band by %d m/s²',
    ([height, expected]) => {
      const into = new Float64Array(3)
      home(
        0,
        new Float64Array([10, 0, 0]),
        into,
        { center_m: [1000, 1000], height_m: 100, radius_m: 1000 },
        new Float64Array([1000, 1000, height]),
        { ...model.roost, band_m: 4, stiffness_per_s2: 0.25 }
      )
      expect(into[2]).toBeCloseTo(expected, 9)
    }
  )
})
