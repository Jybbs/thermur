// @vitest-environment happy-dom
import { mount }                    from '@vue/test-utils'
import { afterAll, expect, it, vi } from 'vitest'
import { defineComponent, h }       from 'vue'

import { MIXES } from '../../../../docs/.vitepress/lib/identity.ts'
import source    from '../../../../docs/.vitepress/lib/rendered/identity.json' with { type: 'json' }
import sheet     from '../../../../docs/.vitepress/theme/styles/front/hero.css?raw'

import { declared } from '../../common/sheets.ts'

vi.resetModules()
vi.doMock('vitepress/theme-without-fonts', () => ({
  VPImage: defineComponent({
    props: { image: { required: true, type: Object } },
    setup: ({ image }) => () =>
      h('img', { 'alt': image.alt, 'data-dark': image.dark, 'data-light': image.light })
  })
}))

const { default: FrontHero } = await import('../../../../docs/.vitepress/theme/front/hero.ts')

afterAll(() => {
  vi.doUnmock('vitepress/theme-without-fonts')
  vi.resetModules()
})

it('sets the wordmark in each scheme as the page’s heading over the tagline', () => {
  const hero  = mount(FrontHero)
  const image = hero.find('h1 img')
  expect(image.attributes()).toMatchObject({
    'alt'        : 'Thermur',
    'data-dark'  : `/${source.marks.wordmark.dark}`,
    'data-light' : `/${source.marks.wordmark.light}`
  })
  expect(hero.find('p').text()).toBe(source.tagline.text)
})

it('sets the front page’s tagline at its own share of the ink, in the light scheme alone', () => {
  expect(MIXES['--th-tagline-front']).toEqual({ kind: 'text', role: 'ink', share: source.tagline.front })
  expect(declared('color', ':root:not(.dark) .front-hero-tagline', sheet)).toBe('var(--th-tagline-front)')
})
