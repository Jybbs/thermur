import { type VueWrapper, mount } from '@vue/test-utils'
import { vi } from 'vitest'

import ResultsScaling from '../../../docs/.vitepress/theme/still-air.ts'

/**
 * Mounts the still-air widget as a column `column` px wide lays it out, with its
 * drawing's host `host` px wide, resolving once it has drawn at that width.
 */
export const mountAt = async (column: number, host: number): Promise<VueWrapper> => {
  vi.spyOn(HTMLElement.prototype, 'clientWidth', 'get').mockImplementation(function (this: HTMLElement) {
    return this.classList.contains('sb-svg-host') ? host : column
  })
  const wrapper = mount(ResultsScaling, { attachTo: document.body })
  await wrapper.vm.$nextTick()
  return wrapper
}
