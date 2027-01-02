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

/**
 * Leaves out the composite's point at the sweep's `place` from `statistic`,
 * the first place at zero and the last at minus one, as a sweep missing that
 * reading writes it.
 */
const omitted =
  (place: number, statistic: string) =>
  (swept: Record<string, unknown>): Record<string, unknown> => {
    const statistics = swept.statistics as Record<string, Flights>
    const points = statistics[statistic]!.flocking!
    const dropped = points.at(place)
    return {
      ...swept,
      statistics: {
        ...statistics,
        [statistic]: { ...statistics[statistic], flocking: points.filter(point => point !== dropped) }
      }
    }
  }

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

  it('names the one size in its heading and offers no size to show all of', async () => {
    const wrapper = await mounted(single, 624, 594)

    expect(wrapper.find('.sb-head h3').text()).toBe('One flock size across seven normed statistics')
    expect(wrapper.find('.sb-reset').exists()).toBe(false)
    expect(wrapper.find('.sb-fixed').text()).toBe('Control')
  })
})

describe('ResultsScaling over a sweep leaving out one size’s reading', () => {
  it('draws the control at every size where the composite’s largest polarization point is missing', async () => {
    const wrapper = await mounted(omitted(-1, 'polarization'), 624, 594)
    await wrapper.find('.sb-fixed').trigger('click')

    expect(wrapper.find('.sb-svg-host').html()).not.toMatch(/NaN|Infinity/u)
    expect(wrapper.findAll('.sb-ribbon-fixed')).toHaveLength(wrapper.findAll('.sb-ribbon-stroke').length)
  })

  it('reads the group speed at each size as that size measured it where the first is missing', async () => {
    const swept = (await import(SWEPT, { with: { type: 'json' } })).default
    const second = (swept.statistics as Record<string, Flights>).group_speed_m_s!.flocking![1]!
    const wrapper = await mounted(omitted(0, 'group_speed_m_s'), 624, 594)

    expect(wrapper.findAll('.sb-mini-svg')[0]!.attributes('aria-label')).toContain(
      `10 drones not measured, ${second.size} drones ${second.mean!.toFixed(2)} m/s`
    )
  })
})
