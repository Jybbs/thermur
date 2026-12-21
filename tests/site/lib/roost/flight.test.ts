import { describe, expect, it } from 'vitest'

import {
  MEASURES,
  ROOST,
  type Reading,
  headings,
  height,
  profile,
  said,
  spacing
} from '../../../../docs/.vitepress/lib/roost/flight.ts'

it('counts each drone in its altitude band and leaves empty bands at zero', () => {
  const bins = profile(new Float64Array([0, 0, -1, 0, 0, 9, 0, 0, 10, 0, 0, 19, 0, 0, 300]))
  expect(bins.slice(0, 3)).toEqual([1, 2, 0])
  expect(bins.reduce((a, b) => a + b)).toBe(3)
})

describe('spacing', () => {
  it('returns zero with fewer than two drones', () => {
    expect(spacing(new Float64Array(0))).toBe(0)
    expect(spacing(new Float64Array([1, 2, 3]))).toBe(0)
  })

  it('reads the mean distance to each drone’s nearest neighbor', () => {
    const positions = new Float64Array([0, 0, 0, 3, 4, 0, 3, 4, 12])
    expect(spacing(positions)).toBeCloseTo((5 + 5 + 12) / 3, 6)
  })
})

describe('headings', () => {
  it('returns zero polarization and spread when no drone moves or headings cancel', () => {
    const still = new Float64Array([0, 0, 0, 10, 0, 0])
    expect(headings(still, still)).toEqual({ polarization: 0, spread: 0 })

    const before = new Float64Array([0, 0, 0, 0, 0, 0])
    const cancel = new Float64Array([1, 0, 0, -1, 0, 0])
    expect(headings(cancel, before)).toEqual({ polarization: 0, spread: 0 })
  })

  it('measures unit polarization for parallel motion and ignores stationary drones', () => {
    const before = new Float64Array([0, 0, 0, 10, 0, 0, 20, 0, 0])
    const now = new Float64Array([5, 0, 0, 10, 0, 0, 25, 0, 0])
    const result = headings(now, before)
    expect(result.polarization).toBeCloseTo(1, 6)
    expect(result.spread).toBeCloseTo(0, 6)
  })

  it('measures spread in degrees for diverging headings', () => {
    const before = new Float64Array([0, 0, 0, 0, 0, 0])
    const now = new Float64Array([1, 0, 0, 0, 1, 0])
    const result = headings(now, before)
    expect(result.polarization).toBeCloseTo(Math.SQRT1_2, 6)
    expect(result.spread).toBeCloseTo(45, 6)
  })
})

describe('height', () => {
  it('returns zeroes for an empty flock and mean, low, and high otherwise', () => {
    expect(height(new Float64Array(0))).toEqual({ height: 0, high: 0, low: 0 })
    const positions = new Float64Array([0, 0, 120, 10, 20, 150, 30, 40, 180])
    expect(height(positions)).toEqual({ height: 150, high: 180, low: 120 })
  })
})

describe('said', () => {
  it('writes a dash before the first measured reading and formatted units after', () => {
    const unmeasured: Reading = {
      height: ROOST.height,
      high: ROOST.height,
      low: ROOST.height,
      polarization: null,
      seconds: 0,
      spacing: 16,
      spread: null
    }
    expect(MEASURES.map(measure => said(measure, unmeasured))).toEqual(['–', '–', '–'])

    const measured: Reading = { ...unmeasured, height: 152.4, polarization: 0.962, spacing: 18.44, spread: 8.2 }
    expect(MEASURES.map(measure => said(measure, measured))).toEqual(['0.96', '18.4 m', '152 m'])
  })
})
