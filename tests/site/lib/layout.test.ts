import { expect, it } from 'vitest'

import { mix }     from '../../../docs/.vitepress/lib/common.ts'
import { shadeOf } from '../../../docs/.vitepress/lib/identity.ts'
import { nightOf } from '../../../docs/.vitepress/lib/layout.ts'
import source      from '../../../docs/.vitepress/lib/rendered/identity.json' with { type: 'json' }

it('draws the night’s ground and gray toward black and the ink from the dark ground', () => {
  const ground = shadeOf('ground', 'dark', source)
  expect(nightOf(source).ground).toBe(mix(ground, '#000000', 0.22))
  expect(nightOf(source).gray).toBe(mix(ground, shadeOf('ink', 'dark', source), 0.44))
})
