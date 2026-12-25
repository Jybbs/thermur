// @vitest-environment happy-dom
import { expect, it } from 'vitest'

import { STATISTICS } from '../../../../docs/.vitepress/lib/results/still-air.ts'
import { mountAt } from '../../common/still-air.ts'

it('names each tab of the vertical stage by its statistic, without its slope', async () => {
  const tabs = (await mountAt(390, 360)).findAll('.sb-m-tab')

  expect(tabs.map(tab => tab.attributes('aria-label'))).toEqual(STATISTICS.map(stat => stat.name))
})
