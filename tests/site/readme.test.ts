// @vitest-environment happy-dom
import { expect, it } from 'vitest'

import readme from '../../.github/README.md?raw'
import source from '../../docs/.vitepress/lib/rendered/identity.json' with { type: 'json' }

it('sets the identity’s tagline as the heading beneath the wordmark', () => {
  expect(readme).toContain(`</picture></a>\n\n### *${source.tagline.text}*\n`)
})

it('links the wordmark, the flight, and each card to its page in both color schemes', () => {
  const folder = '../docs/pages/public/readme'
  const pictures = new DOMParser().parseFromString(readme, 'text/html').querySelectorAll('picture')
  const links = [...pictures].map(picture => {
    const dark = picture.querySelector('source')
    const light = picture.querySelector('img')?.getAttribute('src')
    expect([...picture.children].map(child => child.tagName)).toEqual(['SOURCE', 'IMG'])
    expect(dark?.getAttribute('media')).toBe('(prefers-color-scheme: dark)')
    expect(dark?.getAttribute('srcset')).toBe(light?.replace('-light.', '-dark.'))
    return [picture.closest('a')?.getAttribute('href'), light]
  })
  expect(links).toEqual([
    ['https://thermur.fyi/', 'https://thermur.fyi/wordmark-light.png'],
    ['https://thermur.fyi/roost', `${folder}/flight-light.webp`],
    ['https://thermur.fyi/', `${folder}/watch-light.svg`],
    ['https://thermur.fyi/data/', `${folder}/fetch-light.svg`],
    ['https://thermur.fyi/methods/rules', `${folder}/fly-light.svg`]
  ])
})

it('installs the tools before entering the clone, then flies the sample and checks the project', () => {
  const commands = /## ⌨️ Quick Start\n\n```bash\n(.*?)```/su.exec(readme)?.[1]
  expect(commands?.trim().split('\n')).toEqual([
    'git clone https://github.com/Jybbs/thermur.git',
    'mise trust thermur',
    'mise -C thermur install',
    'cd thermur',
    'mise exec -- thermur fetch sample',
    'mise exec -- thermur fly',
    'mise doctor project'
  ])
})

it.for(['https://doi.org/10.20383/102.0314', '../CITATION.cff', 'CONTRIBUTING.md'])(
  'links %s from the credit to the plume dataset',
  target => {
    expect(readme.split('## ©️ Credit and License')[1]).toContain(`](${target})`)
  }
)

it('wraps each badge’s label and value in a ruby, whose base stays on one line', () => {
  document.body.innerHTML = readme
  const badges = [...document.querySelectorAll('a')].filter(link => link.querySelectorAll(':scope > img').length === 2)
  expect(badges).not.toHaveLength(0)
  expect(badges.map(link => [link.parentElement!.tagName, link.nextElementSibling?.tagName])).toEqual(
    badges.map(() => ['RUBY', 'RT'])
  )
})
