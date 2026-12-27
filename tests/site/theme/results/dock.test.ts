// @vitest-environment happy-dom
import { mount } from '@vue/test-utils'
import { expect, it, vi } from 'vitest'

import { SIZES, UNNORMED, counted } from '../../../../docs/.vitepress/lib/results/still-air.ts'
import { renderCompanionChart } from '../../../../docs/.vitepress/theme/results/dock.ts'
import { mountAt } from '../../common/still-air.ts'

it('reads each card’s figure as a number of drones, showing the figure alone', async () => {
  const counts = (await mountAt(624, 594)).findAll('.sb-db-id')

  expect(counts.map(count => count.text())).toEqual(SIZES.map(size => `${counted(size)} drones`))
  expect(counts[0]!.find('.visually-hidden').text()).toBe('drones')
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
