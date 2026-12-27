// @vitest-environment happy-dom
import { describe, expect, it } from 'vitest'

import readme from '../../.github/README.md?raw'
import { projectFacts } from '../../docs/.vitepress/lib/manifest.ts'
import source from '../../docs/.vitepress/lib/rendered/identity.json' with { type: 'json' }
import dark from '../../docs/pages/public/readme/nameplate-dark.svg?raw'
import light from '../../docs/pages/public/readme/nameplate-light.svg?raw'
import { held, styled } from './common/sheets.ts'

/**
 * Each end of a loop beside the selectors that name its frame, since happy-dom
 * rewrites a keyword standing alone as its percentage and leaves one in a list
 * as the sheet writes it.
 */
const ENDS = { first: ['from', '0%'], last: ['to', '100%'] }

/**
 * Reads the still picture and the stylesheet of the nameplate whose text is
 * `svg`.
 */
function drawn(svg: string): { picture: Element; sheet: string } {
  const picture = new DOMParser().parseFromString(svg, 'image/svg+xml').documentElement
  return { picture, sheet: picture.querySelector('style')!.textContent }
}

/**
 * Lists every moving bird of the nameplate whose text is `svg` as it stands at
 * one end of the loop, each by its outlines, their fills, and its pose. The
 * list is sorted, since a bird may end the loop in the place of another drawn
 * alike.
 */
function flocked(end: keyof typeof ENDS, svg: string): string[] {
  const { picture, sheet } = drawn(svg)
  const loops = new Map(looped(sheet).map(loop => [loop.name, loop]))
  const poses = new Map(
    styled(sheet).map(({ selectorText, style }) => {
      const [name] = style.getPropertyValue('animation').split(' ')
      return [selectorText.slice(1), posed(end, loops.get(name!)!)]
    })
  )
  const stood = (part: Element): string | null | undefined =>
    part.hasAttribute('class') ? poses.get(part.getAttribute('class')!) : part.getAttribute('fill')
  return [...picture.querySelectorAll('g[class]')]
    .map(bird => [bird, ...bird.children].flatMap(part => [stood(part), part.getAttribute('d')]).join(' '))
    .toSorted()
}

/**
 * Lists the `@keyframes` rules of the stylesheet whose text is `sheet`.
 */
function looped(sheet: string): CSSKeyframesRule[] {
  return held(sheet).filter(rule => 'name' in rule) as CSSKeyframesRule[]
}

/**
 * Reads what the frame at one end of `loop` declares, writing each turn as the
 * angle from 0 to 360 degrees it leaves the bird at.
 */
function posed(end: keyof typeof ENDS, loop: CSSKeyframesRule): string {
  const frames = [...loop.cssRules] as CSSKeyframeRule[]
  const { style } = frames.find(({ keyText }) => keyText.split(',').some(key => ENDS[end].includes(key.trim())))!
  return style.cssText.replaceAll(/(?<=rotate\()[\d.-]+/gu, turn => (((Number(turn) % 360) + 360) % 360).toFixed(1))
}

it('opens on the nameplate drawn for each scheme, linked to the site', () => {
  document.body.innerHTML = readme
  const link = document.querySelector('a')!
  const image = link.querySelector('img')!
  const night = link.querySelector('source')!
  expect(link.getAttribute('href')).toBe(projectFacts(import.meta.url).homepage)
  expect(night.getAttribute('media')).toBe('(prefers-color-scheme: dark)')
  expect(night.getAttribute('srcset')).toBe('../docs/pages/public/readme/nameplate-dark.svg')
  expect(image.getAttribute('src')).toBe('../docs/pages/public/readme/nameplate-light.svg')
  expect(image.getAttribute('width')).toBe('900')
  expect(image.alt).toBe(drawn(light).picture.getAttribute('aria-label'))
  expect(image.alt).toContain('Thermur')
  expect(image.alt).toContain('Drones that see fire as starlings see hawks')
})

it('sets the identity’s tagline as the heading beneath the nameplate', () => {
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

describe.each([
  ['dark', dark],
  ['light', light]
])('the %s nameplate', (_, svg) => {
  const { picture, sheet } = drawn(svg)

  it('holds to the still picture under reduced motion', () => {
    const others = held(sheet).filter(rule => !('name' in rule)) as CSSMediaRule[]
    expect(others.map(rule => rule.conditionText)).toEqual(['(prefers-reduced-motion:no-preference)'])
    expect(picture.querySelectorAll('[style]')).toHaveLength(0)
  })

  it('draws outlines alone and loads nothing from outside', () => {
    const names = new Set([...picture.querySelectorAll('*')].map(node => node.localName))
    expect([...names].toSorted()).toEqual(['g', 'path', 'rect', 'style'])
    expect(svg).not.toMatch(/@font-face|@import|\bhref=|\burl\(|xml-stylesheet/u)
  })

  it('keeps an even 2 px non-scaling border around the viewport', () => {
    const border = [...picture.querySelectorAll('rect')].at(-1)!
    expect(picture.getAttribute('viewBox')).toBe('0 0 900 232')
    expect(border.getAttribute('fill')).toBe('none')
    expect(border.getAttribute('stroke-width')).toBe('4')
    expect(border.getAttribute('vector-effect')).toBe('non-scaling-stroke')
  })

  it('matches each animation selector to a bird group or one of its outlines', () => {
    const parts = [...picture.querySelectorAll('g[class], g[class] > path[class]')]
    const selectors = styled(sheet).map(rule => rule.selectorText)
    expect(parts).not.toHaveLength(0)
    expect(parts.map(part => `.${part.getAttribute('class')}`).toSorted()).toEqual(selectors.toSorted())
  })

  it('ends its loop where it began', () => {
    const timings = new Set(styled(sheet).map(rule => rule.style.getPropertyValue('animation').replace(/^\w+ /u, '')))
    expect([...timings]).toEqual([expect.stringMatching(/ infinite$/u)])
    expect(looped(sheet)).not.toHaveLength(0)
    expect(flocked('last', svg)).toEqual(flocked('first', svg))
  })
})
