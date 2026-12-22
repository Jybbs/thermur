// @vitest-environment happy-dom
import type { DOMWrapper } from '@vue/test-utils'
import { expect, it } from 'vitest'

import { sampleCurveY } from '../../../../docs/.vitepress/lib/results/ribbons.ts'
import { SIZES, STATISTICS } from '../../../../docs/.vitepress/lib/results/still-air.ts'
import { mountAt } from '../../common/still-air.ts'

/**
 * Whether the line `ribbon` draws through its nodes enters the box `label` sets
 * its text in.
 */
const covers = (label: DOMWrapper<Element>, ribbon: DOMWrapper<Element>): boolean => {
  const baseline = Number(label.attributes('y'))
  const left = Number(label.attributes('x'))
  const size = Number(label.attributes('font-size'))
  // JetBrains Mono advances 0.6 em a character, and the sheet tracks SVG text 0.1 em
  const width = Math.ceil(label.text().length * size * 0.7)
  const nodes = ribbon.findAll('circle.sb-node').map(node => {
    const { cx, cy } = node.attributes()
    return { x: Number(cx), y: Number(cy) }
  })
  return Array.from({ length: width }, (_, step) => sampleCurveY(nodes, left + step)).some(
    y => y > baseline - size && y < baseline + 1
  )
}

it('sets the norm’s label just right of the first axis, above the line at 1×', async () => {
  const label = (await mountAt(624, 594)).find('.sb-norm-label')

  expect(label.attributes()).toMatchObject({ x: '65', y: '154' })
})

it('draws no ribbon across the norm’s label in the column a 1280 px window gives', async () => {
  const wrapper = await mountAt(624, 594)
  const label = wrapper.find('.sb-norm-label')

  const crossed = wrapper.findAll('.sb-ribbon-group').map(ribbon => covers(label, ribbon))

  expect(crossed).toEqual(SIZES.map(() => false))
})

it('names each pillar tab by its statistic, not by the two rows it is set in', async () => {
  const tabs = (await mountAt(624, 594)).findAll('[role="tab"]')

  expect(tabs.map(tab => tab.attributes('aria-label'))).toEqual(STATISTICS.map(stat => stat.name))
})
