import { createMarkdownRenderer, disposeMdItInstance } from 'vitepress'
import { expect } from 'vitest'

import { githubSlug, strayFragments } from '../../../docs/.vitepress/lib/fragments.ts'
import { test } from '../common/repository.ts'

const README = [
  '<a id="start"></a>',
  '',
  '## ⌨️ Quick Start',
  '',
  '## 🐦‍⬛ The Flock',
  '',
  '## Usage',
  '',
  '## Usage',
  '',
  '## Tagged {#tagged}',
  '',
  '## The `mise links` *Task*',
  '',
  '## Tom &amp; Jerry',
  '',
  '## ![Logo](logo.png) Title',
  '',
  '## :rocket: Launch',
  '',
  '## Happy :)',
  '',
  '## Note^[inline]',
  '',
  '## Cited[^1]',
  '',
  '[^1]: A note.',
  '',
  'A line holding <a name="named"></a> its own anchor.',
  ''
].join('\n')

test.for([
  ['⌨️ Quick Start', '\u{FE0F}-quick-start'],
  ['🐦‍⬛ The Flock', '\u{200D}-the-flock'],
  ['🔥 Thermur', '-thermur'],
  ['5. Monitoring & Metrics', '5-monitoring--metrics'],
  ['snake_case and kebab-case', 'snake_case-and-kebab-case']
] as const)('the heading %s takes the fragment GitHub writes', ([heading, fragment]) => {
  expect(githubSlug(heading)).toBe(fragment)
})

test('a fragment GitHub writes passes, percent-encoded or raw, across files and within one', async ({ repository }) => {
  repository.write('.github/README.md', README)
  repository.write('.github/Guide Notes.md', '## Notes\n')
  repository.write(
    '.github/CONTRIBUTING.md',
    [
      '[a](README.md#%EF%B8%8F-quick-start)',
      '[b](README.md#\u{FE0F}-quick-start)',
      '[c](README.md#%E2%80%8D-the-flock)',
      '[d](README.md#usage-1)',
      '[e](README.md#start)',
      '[j](README.md#the-mise-links-task)',
      '<a href="README.md#usage">k</a>',
      '[l](README.md#named)',
      '[n](README.md#tom--jerry)',
      '[o](README.md#-title)',
      '[p](/.github/README.md#usage)',
      '[q](//example.org/x.md#y)',
      '[r](README.md#rocket-launch)',
      '[s](README.md#cited1)',
      '[t](README.md#happy-)',
      '[u](README.md#noteinline)',
      '[m](Guide%20Notes.md#notes)',
      '[f](#notes)',
      '[g](https://example.org/#nowhere)',
      '[h](../docs/page.html#nowhere)',
      '[i](README.md)',
      '',
      '## Notes'
    ].join('\n\n')
  )

  expect(await strayFragments(['.github/README.md', '.github/CONTRIBUTING.md'], repository.metaUrl)).toEqual([])
})

test('a fragment GitHub writes for no heading is named beside its line', async ({ repository }) => {
  repository.write('.github/README.md', README)
  repository.write(
    '.github/CONTRIBUTING.md',
    [
      '[a](README.md#-quick-start)',
      '[b](README.md#tagged)',
      '[c](#Notes)',
      '[d](GONE.md#notes)',
      '<p><a href="#gone">e</a></p>',
      '[f](README.md#)',
      '',
      '## Notes'
    ].join('\n\n')
  )

  expect(await strayFragments(['.github/CONTRIBUTING.md'], repository.metaUrl)).toEqual([
    '.github/CONTRIBUTING.md:1: `README.md#-quick-start` names no heading GitHub writes in ' + '`.github/README.md`',
    '.github/CONTRIBUTING.md:3: `README.md#tagged` names no heading GitHub writes in `.github/README.md`',
    '.github/CONTRIBUTING.md:5: `#Notes` names no heading GitHub writes in `.github/CONTRIBUTING.md`',
    '.github/CONTRIBUTING.md:7: `GONE.md#notes` names no heading GitHub writes in ' + '`.github/GONE.md`',
    '.github/CONTRIBUTING.md:9: `#gone` names no heading GitHub writes in `.github/CONTRIBUTING.md`',
    '.github/CONTRIBUTING.md:11: `README.md#` names no heading GitHub writes in `.github/README.md`'
  ])
})

test('reads past an earlier renderer and leaves none behind for a later build', async ({ repository }) => {
  repository.write('.github/README.md', '## Tagged {#tagged}\n\n[a](#tagged)\n')
  await createMarkdownRenderer(process.cwd())
  try {
    expect(await strayFragments(['.github/README.md'], repository.metaUrl)).toEqual([
      '.github/README.md:3: `#tagged` names no heading GitHub writes in `.github/README.md`'
    ])
    const html = await (await createMarkdownRenderer(process.cwd())).renderAsync('## Tagged {#tagged}\n')
    expect(html).toContain('id="tagged"')
  } finally {
    disposeMdItInstance()
  }
})
