import { describe, expect, it } from 'vitest'

import * as ribbons from '../../../../docs/.vitepress/lib/results/ribbons.ts'
import * as stillAir from '../../../../docs/.vitepress/lib/results/still-air.ts'

describe('the still-air sweep data', () => {
  it('loads all six flock sizes and seven normed statistics from still-air.json', () => {
    expect(stillAir.SIZES).toEqual([10, 30, 100, 300, 1000, 3000])
    expect(stillAir.SIZE_LABELS).toEqual(['10', '30', '100', '300', '1K', '3K'])
    expect(stillAir.STATISTICS).toHaveLength(7)
    expect(stillAir.UNNORMED).toHaveLength(2)
    expect(stillAir.SERIES_SWATCHES).toHaveLength(6)
    expect(stillAir.SPEED_BY_SIZE.flock).toBeCloseTo(-0.94, 1)
    expect(stillAir.SPEED_BY_SIZE.norm).toBe(-0.13)
  })

  it('scales each statistic over its declared norm figure and formats its norm caption', () => {
    const polarization = stillAir.STATISTICS.find(stat => stat.key === 'polarization')!
    const border = stillAir.STATISTICS.find(stat => stat.key === 'border_density')!
    const speedCorr = stillAir.STATISTICS.find(stat => stat.key === 'speed_correlation_ratio')!
    const wave = stillAir.STATISTICS.find(stat => stat.key === 'wave_speed_m_s')!

    expect(polarization.norm).toBe('0.96 ± 0.03')
    expect(border.norm).toBe('above 1')
    expect(speedCorr.norm).toBe('0.36')
    expect(wave.norm).toBe('30 ± 10')
    expect(wave.unit).toBe('m/s')
    expect(stillAir.normBandBounds(border)).toEqual([1, 10])
    expect(stillAir.normBandBounds(speedCorr)).toBeNull()
    expect(stillAir.normBandBounds(polarization)?.[0]).toBeCloseTo(1 - 0.03 / 0.96, 4)
  })
})

describe('formatting and scale helpers', () => {
  it('formats counts, ratios, raw values, and signed slopes', () => {
    const wave = stillAir.STATISTICS.find(stat => stat.key === 'wave_speed_m_s')!
    const polarization = stillAir.STATISTICS.find(stat => stat.key === 'polarization')!

    expect(stillAir.counted(3000)).toBe('3,000')
    expect(stillAir.ratio(0.894)).toBe('0.89')
    expect(stillAir.signed(null)).toBe('—')
    expect(stillAir.signed(0.564)).toBe('+0.56')
    expect(stillAir.signed(-0.072)).toBe('−0.07')
    expect(stillAir.sloped({ error: 0.03, slope: 0.564 })).toBe('+0.56')
    expect(stillAir.sloped({ error: 0.03, slope: 0.564 }, true)).toBe('+0.56 ± 0.03')
    expect(stillAir.sloped({ error: null, slope: 0.564 }, true)).toBe('+0.56')
    expect(stillAir.sloped(null, true)).toBe('—')
    expect(stillAir.rawLabel(wave, 5)).toMatch(/^\d+\.\d m\/s$/u)
    expect(stillAir.rawLabel(wave, 0)).toMatch(/^\d+\.\d{2} m\/s$/u)
    expect(stillAir.rawLabel(polarization, 0)).toMatch(/^\d+\.\d{2}$/u)
    expect(stillAir.rawLabel({ ...wave, over: [{ error: null, mean: null, size: 10 }] }, 0)).toBe('—')
  })

  it('clamps values, maps logarithmic scales, and computes dock bar widths', () => {
    const scale = stillAir.logOf(stillAir.RATIOS, [300, 0])

    expect(stillAir.within(0.01, stillAir.RATIOS)).toBe(0.1)
    expect(stillAir.within(50, stillAir.RATIOS)).toBe(10)
    expect(stillAir.within(1, stillAir.RATIOS)).toBe(1)
    expect(scale(1)).toBeCloseTo(150, 5)
    expect(scale(10)).toBeCloseTo(0, 5)
    expect(stillAir.ratioBarWidth(null)).toBe(0)
    expect(stillAir.ratioBarWidth(0.1)).toBe(6)
    expect(stillAir.ratioBarWidth(1)).toBeCloseTo(50, 4)
    expect(stillAir.ratioBarWidth(10)).toBe(100)
  })
})

describe('companion chart scales', () => {
  it('places a single zero reading inside the scale', () => {
    const { high, low } = stillAir.companionScale([{ error: null, mean: 0, size: 10 }])
    expect(low).toBeLessThan(0)
    expect(high).toBeGreaterThan(0)
  })

  it('keeps a finite scale for a single reading without an error estimate', () => {
    const { high, low } = stillAir.companionScale([{ error: null, mean: 10, size: 10 }])
    expect(low).toBeLessThan(10)
    expect(high).toBeGreaterThan(10)
  })

  it('lays a companion domain around every measured mean and its error', () => {
    const { high, low, ticks } = stillAir.companionScale([
      { error: 0.5, mean: 10, size: 10 },
      { error: null, mean: null, size: 30 },
      { error: null, mean: 20, size: 100 }
    ])

    expect(low).toBeCloseTo(8.45, 10)
    expect(high).toBeCloseTo(21.05, 10)
    expect(ticks.length).toBeGreaterThan(0)
    expect(ticks.length).toBeLessThanOrEqual(3)
    expect(Math.min(...ticks)).toBeGreaterThanOrEqual(low)
    expect(Math.max(...ticks)).toBeLessThanOrEqual(high)
  })
})

describe('a companion domain holding a single value', () => {
  it.for([
    {
      domain: [8.991, 10.989],
      name: 'one value',
      points: [
        { error: null, mean: 9.99, size: 10 },
        { error: 0, mean: 9.99, size: 30 }
      ]
    },
    { domain: [-0.1, 0.1], name: 'zero throughout', points: [{ error: null, mean: 0, size: 10 }] }
  ])('lays a domain of $name out a tenth wider each side, with a tick inside it', ({ domain, points }) => {
    const { high, low, ticks } = stillAir.companionScale(points)

    expect(low).toBeCloseTo(domain[0]!, 10)
    expect(high).toBeCloseTo(domain[1]!, 10)
    expect(ticks.length).toBeGreaterThan(0)
    expect(Math.min(...ticks)).toBeGreaterThanOrEqual(low)
    expect(Math.max(...ticks)).toBeLessThanOrEqual(high)
  })
})

describe('a companion chart measuring nothing', () => {
  it.for([
    { name: 'no point', points: [] },
    {
      name: 'no measured mean',
      points: [
        { error: null, mean: null, size: 10 },
        { error: 0.5, mean: null, size: 30 }
      ]
    }
  ])('reads zero to one with no margin where it holds $name', ({ points }) => {
    expect(stillAir.companionScale(points)).toEqual({ high: 1, low: 0, ticks: [0, 0.4, 0.8] })
  })
})

describe('smooth ribbon and magnetic curve geometry', () => {
  const pts: ribbons.Coord[] = [
    { x: 0, y: 100 },
    { x: 100, y: 50 },
    { x: 200, y: 150 }
  ]

  it('builds horizontal and vertical smooth cubic paths and closed bands', () => {
    expect(ribbons.smoothPath([], false)).toBe('')
    expect(ribbons.smoothPath(pts, false)).toContain('M0.0,100.0 C50.0,100.0 50.0,50.0 100.0,50.0')
    expect(ribbons.smoothPath(pts, true)).toContain('M0.0,100.0 C0.0,75.0 100.0,75.0 100.0,50.0')

    const lowers = pts.map(pt => ({ x: pt.x, y: pt.y + 10 }))
    expect(ribbons.bandPath([], lowers, false)).toBe('')
    expect(ribbons.bandPath(pts, [], false)).toBe('')
    expect(ribbons.bandPath(pts, lowers, false)).toMatch(/^M0\.0,100\.0 .* L200\.0,160\.0 .* Z$/u)
    expect(ribbons.bandPath(pts, lowers, true)).toMatch(/^M0\.0,100\.0 .* L200\.0,160\.0 .* Z$/u)
  })

  it.each([
    { at: 77, ribbon: 0, x: 100 },
    { at: 76, ribbon: null, x: 76 },
    { at: 130, ribbon: null, x: 130 }
  ])('captures a vertical ribbon only within reach across it: x $at', ({ at, ribbon, x }) => {
    const upright = pts.map(point => ({ x: point.y, y: point.x }))
    const field = { axes: 3, first: 0, last: 200, ribbons: [upright], vertical: true }

    expect(ribbons.captureRibbon(field, { x: at, y: 0 })).toEqual({ axis: 0, ribbon, x, y: 0 })
  })

  it('samples curve height at endpoints, midpoints, and empty paths', () => {
    expect(ribbons.sampleCurveY([], 50)).toBe(0)
    expect(ribbons.sampleCurveY(pts, -10)).toBe(100)
    expect(ribbons.sampleCurveY(pts, 250)).toBe(150)
    expect(ribbons.sampleCurveY(pts, 50)).toBeCloseTo(75, 1)
    expect(ribbons.sampleCurveY(pts, 150)).toBeCloseTo(100, 1)
  })
})
