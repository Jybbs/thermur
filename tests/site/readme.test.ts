// @vitest-environment happy-dom
import { expect, it } from 'vitest'

import readme from '../../.github/README.md?raw'
import source from '../../docs/.vitepress/lib/rendered/identity.json' with { type: 'json' }

it('sets the identity’s tagline as the heading beneath the wordmark', () => {
  expect(readme).toContain(`</picture></a>\n\n### *${source.tagline.text}*\n`)
})

it('wraps each badge’s label and value in a ruby, whose base stays on one line', () => {
  document.body.innerHTML = readme
  const badges = [...document.querySelectorAll('a')].filter(link => link.querySelectorAll(':scope > img').length === 2)
  expect(badges).not.toHaveLength(0)
  expect(badges.map(link => [link.parentElement!.tagName, link.nextElementSibling?.tagName])).toEqual(
    badges.map(() => ['RUBY', 'RT'])
  )
})
