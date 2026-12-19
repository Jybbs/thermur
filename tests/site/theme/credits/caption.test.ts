// @vitest-environment node
import { createMarkdownRenderer, disposeMdItInstance } from 'vitepress'
import { afterAll, describe, expect, it, vi }          from 'vitest'

import page         from '../../../../docs/pages/data/index.md?raw'
import credit       from '../../../../docs/.vitepress/lib/rendered/credit.json' with { type: 'json' }
import caption      from '../../../../docs/.vitepress/theme/styles/credits/caption.css?raw'
import { declared } from '../../common/sheets.ts'

vi.resetModules()
vi.doMock('vitepress', () => ({ withBase: (to: string) => `/base${to}` }))

const { creditCaption } = await import('../../../../docs/.vitepress/theme/credits/caption.ts')

/**
 * The selector of the link closing a caption.
 */
const LINK = '.vp-doc .credits-link'

afterAll(() => {
  disposeMdItInstance()
  vi.doUnmock('vitepress')
  vi.resetModules()
})

it('closes the caption’s own words on a link to the Data page’s credits, named for the record’s dataset', () => {
  const [words, link] = creditCaption('What the figure shows.').children as [string, { props: object }]
  expect(words).toBe('What the figure shows. ')
  expect(link.props).toMatchObject({ href: '/base/data/#credits', title: credit.title })
})

it('reaches the page’s last heading, over the lines naming the record’s dataset and its license', async () => {
  disposeMdItInstance()
  const html    = await (await createMarkdownRenderer(process.cwd())).renderAsync(page)
  const section = html.slice(html.lastIndexOf('<h2 '))
  expect(section).toMatch(/^<h2 id="credits"/u)
  expect(section).toContain(`>${credit.title}</a>`)
  expect(section).toContain(`>${credit.license}</a>`)
})

describe('the link’s sheet', () => {
  it('holds the 24 px WCAG 2.2 sets at least for a press', () => {
    expect(declared('display', LINK, caption)).toBe('inline-block')
    expect(declared('min-height', LINK, caption)).toBe('1.5rem')
  })

  it('sets it in the mono and the faintest text until it is reached', () => {
    expect(caption).toMatch(/\.vp-doc \.credits-link \{[^}]*var\(--vp-font-family-mono\)/u)
    expect(declared('color', LINK, caption)).toBe('var(--vp-c-text-3)')
    const reached = `${LINK}:is(:hover, :focus-visible, :active)`
    expect(declared('color', reached, caption)).toBe('var(--vp-c-text-1)')
  })
})
