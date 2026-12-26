import { expect, it } from 'vitest'

import { mix } from '../../../docs/.vitepress/lib/common.ts'
import { shadeOf } from '../../../docs/.vitepress/lib/identity.ts'
import { nightOf } from '../../../docs/.vitepress/lib/layout.ts'
import source from '../../../docs/.vitepress/lib/rendered/identity.json' with { type: 'json' }

const BLACK = '#000000'

it.each([
  ['gray', shadeOf('ink', 'dark', source), 0.44],
  ['ground', BLACK, 0.22],
  ['ridge', BLACK, 0.52],
  ['scar', BLACK, 0.55],
  ['silhouette', BLACK, 0.42],
  ['sky', BLACK, 0.17],
  ['smoke', shadeOf('ink', 'dark', source), 0.15]
] as const)('draws the night’s %s by mixing the dark ground toward %s by %d', (name, color, share) => {
  expect(nightOf(source)[name]).toBe(mix(shadeOf('ground', 'dark', source), color, share))
})
