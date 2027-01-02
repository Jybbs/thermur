// @vitest-environment happy-dom
import { mount } from '@vue/test-utils'
import { expect, it, vi } from 'vitest'

import { SIZES, UNNORMED, counted } from '../../../../docs/.vitepress/lib/results/still-air.ts'
import { renderCompanionChart } from '../../../../docs/.vitepress/theme/results/dock.ts'
import { mountAt } from '../../common/still-air.ts'

it('reads each card’s figure as a number of drones, showing the figure alone', async () => {
  const wrapper = await mountAt(624, 594)
  const counts = wrapper.findAll('.sb-db-id')

  expect(counts.map(count => count.text())).toEqual(SIZES.map(size => `${counted(size)} drones`))
  expect(counts[0]!.find('.visually-hidden').text()).toBe('drones')
  expect(wrapper.find('.sb-dock-top').text()).toContain('β +0.56 ± 0.03')
})

it.each([
  { name: 'Group speed', values: ['9.43 m/s', '9.42 m/s', '9.14 m/s', '8.77 m/s', '8.62 m/s', '8.45 m/s'] },
  { name: 'Radio connectivity', values: ['77%', '67%', '53%', '41%', '78%', '76%'] }
])('names the $name chart with its mean at each of six flock sizes', async ({ name, values }) => {
  const readings = SIZES.map((size, index) => `${counted(size)} drones ${values[index]!}`)
  const chart = (await mountAt(624, 594)).find(`.sb-mini-svg[aria-label^="${name}"]`)

  expect(chart.attributes('aria-label')).toBe(
    `${name} across ${counted(SIZES.length)} flock sizes: ${readings.join(', ')}`
  )
})

it('keeps a single measurement when slopes and rank correlation are unavailable', async () => {
  const path = '../../../../docs/.vitepress/lib/measured/still-air.json'
  const swept = structuredClone((await import(path, { with: { type: 'json' } })).default)
  swept.sizes = swept.sizes.slice(0, 1)
  swept.slopes = {}
  swept.speed_by_size = { p: null, rho: null }
  for (const key of Object.keys(swept.statistics)) {
    const statistic = swept.statistics[key]
    statistic.flocking = statistic.flocking.slice(0, 1)
    statistic.fixed = statistic.fixed.slice(0, 1)
  }
  vi.resetModules()
  vi.doMock(path, () => ({ default: swept }))
  const { mountAt: mountSparse } = await import('../../common/still-air.ts')
  const wrapper = await mountSparse(624, 594)

  expect(wrapper.findAll('.sb-dock-btn')).toHaveLength(1)
  expect(wrapper.find('.sb-dock-top').text()).toContain('β —')
  expect(wrapper.find('.sb-mini-note').text()).toContain('ρ —')
  expect(wrapper.find('.sb-mini-svg').attributes('aria-label')).toContain('across one flock size:')
  expect(wrapper.find('.sb-mini-svg circle.sb-node').attributes('cx')).toBe('172')
  expect(wrapper.html()).not.toMatch(/NaN|Infinity/u)
  vi.doUnmock(path)
  vi.resetModules()
})

it('names a flock size no seed measured as not measured', () => {
  const speed = UNNORMED[0]!
  const over = speed.over.with(0, { ...speed.over[0]!, error: null, mean: null })
  const actions = {
    onHoverSize: vi.fn<(index: number | null) => void>(),
    onTogglePin: vi.fn<(index: number) => void>()
  }

  const chart = mount({ render: () => renderCompanionChart({ ...speed, over }, null, actions) })

  expect(chart.find('.sb-mini-svg').attributes('aria-label')).toContain(': 10 drones not measured, 30 drones 9.42 m/s')
})
