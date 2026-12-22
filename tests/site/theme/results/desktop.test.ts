// @vitest-environment happy-dom
import { mount } from '@vue/test-utils'
import { expect, it } from 'vitest'

import ResultsScaling from '../../../../docs/.vitepress/theme/still-air.ts'

it('sets the norm’s label just right of the first axis, above the line at 1×', () => {
  const label = mount(ResultsScaling, { attachTo: document.body }).find('.sb-norm-label')

  expect(label.attributes()).toMatchObject({ x: '72', y: '154' })
})
