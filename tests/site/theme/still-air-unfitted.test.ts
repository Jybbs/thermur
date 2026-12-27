// @vitest-environment happy-dom
import type { VueWrapper } from '@vue/test-utils'
import { afterEach, describe, expect, it, vi } from 'vitest'

const SWEPT = '../../../docs/.vitepress/lib/measured/still-air.json'

/**
 * One statistic's points under each flight, as the sweep's file carries them.
 */
type Flights = Record<string, { error: number | null; mean: number | null; size: number }[]>

/**
 * Mounts the still-air widget over the measured sweep as `changed` rewrites
 * it, at the widths `mountAt` takes.
 */
const mounted = async (
  changed: (swept: Record<string, unknown>) => Record<string, unknown>,
  column: number,
  host: number
): Promise<VueWrapper> => {
  const swept = (await import(SWEPT, { with: { type: 'json' } })).default
  vi.doMock(SWEPT, () => ({ default: changed(swept) }))
  const { mountAt } = await import('../common/still-air.ts')
  return mountAt(column, host)
}

/**
 * Leaves out every slope and the rank correlation, as a sweep defining
 * neither writes them.
 */
const unfitted = (swept: Record<string, unknown>) => ({ ...swept, slopes: {}, speed_by_size: null })

/**
 * Keeps only the sweep's first size, each statistic reading one value with no
 * spread, so every domain the widget draws across holds a single point.
 */
const single = (swept: Record<string, unknown>) => ({
  ...unfitted(swept),
  sizes: (swept.sizes as number[]).slice(0, 1),
  statistics: Object.fromEntries(
    Object.entries(swept.statistics as Record<string, Flights>).map(([name, flights]) => [
      name,
      Object.fromEntries(
        Object.entries(flights).map(([flight, points]) => [
          flight,
          points.slice(0, 1).map(({ mean, size }) => ({ error: 0, mean, size }))
        ])
      )
    ])
  )
})

afterEach(() => {
  document.body.innerHTML = ''
  vi.doUnmock(SWEPT)
  vi.resetModules()
})

describe('ResultsScaling over a sweep defining no fit', () => {
  it('reads each slope and the rank correlation the sweep left out as a dash', async () => {
    const wrapper = await mounted(unfitted, 624, 594)
    const notes = wrapper.findAll('.sb-mini-note').map(note => note.text())

    expect(wrapper.find('.sb-dock-top').text()).toContain('β —')
    expect(wrapper.find('.sb-stage svg').text()).toContain('β —')
    expect(notes).toEqual(['ρ — (starlings −0.13)', 'share in the largest radio group · β —'])
  })

  it('reads the active pillar’s slope as a dash once vertical', async () => {
    const wrapper = await mounted(unfitted, 390, 360)

    expect(wrapper.find('.sb-m-slope').text()).toBe('β —')
  })
})

describe('ResultsScaling over a sweep of one size', () => {
  it('draws each companion chart at finite coordinates, naming the one size it measured', async () => {
    const wrapper = await mounted(single, 624, 594)
    const charts = wrapper.findAll('.sb-mini-svg')
    const widths = wrapper.findAll('.sb-mini-hit').map(hit => Number(hit.attributes('width')))

    expect(charts).toHaveLength(2)
    expect(charts.map(chart => chart.html()).join('')).not.toMatch(/NaN|Infinity/u)
    expect(widths.length).toBeGreaterThan(0)
    expect(widths.every(width => Number.isFinite(width))).toBe(true)
    expect(charts.map(chart => chart.attributes('aria-label'))).toEqual(
      charts.map(() => expect.stringContaining(' across one flock size: '))
    )
  })
})
