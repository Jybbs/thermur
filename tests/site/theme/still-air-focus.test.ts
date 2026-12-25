// @vitest-environment happy-dom
import { expect, it } from 'vitest'

import { mountAt } from '../common/still-air.ts'

it('leaves focus on the fixed-speed toggle once “Show all 6” unpins and hides itself', async () => {
  const wrapper = await mountAt(624, 594)
  const reset = wrapper.find<HTMLButtonElement>('.sb-reset')
  await wrapper.findAll('.sb-dock-btn')[4]!.trigger('click')

  reset.element.focus()
  await reset.trigger('click')

  expect(reset.element.disabled).toBe(true)
  expect(document.activeElement).toBe(wrapper.find('.sb-fixed').element)
})
