// @vitest-environment happy-dom
import { describe, expect, it } from 'vitest'

import readme from '../../.github/README.md?raw'
import { projectFacts } from '../../docs/.vitepress/lib/manifest.ts'
import source from '../../docs/.vitepress/lib/rendered/identity.json' with { type: 'json' }
import dark from '../../docs/pages/public/readme/nameplate-dark.svg?raw'
import light from '../../docs/pages/public/readme/nameplate-light.svg?raw'
import { bounded, firstViolation, type Point } from './common/clearance.ts'
import { held, styled } from './common/sheets.ts'

/**
 * Each end of a loop beside the selectors that name its frame, since happy-dom
 * rewrites a keyword standing alone as its percentage and leaves one in a list
 * as the sheet writes it.
 */
const ENDS = { first: ['from', '0%'], last: ['to', '100%'] }
function bracket<T extends { at: number }>(at: number, frames: T[]): [T, T, number] {
  const hi = frames.findIndex(frame => frame.at > at)
  if (hi === 0) return [frames[0]!, frames[0]!, 0]
  if (hi === -1) return [frames.at(-1)!, frames.at(-1)!, 0]
  const [start, end] = [frames[hi - 1]!, frames[hi]!]
  return [start, end, (at - start.at) / (end.at - start.at)]
}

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
  const map = tracks(sheet)
  return listed(picture, part =>
    part.hasAttribute('class') ? posed(end, map.get(part.getAttribute('class')!)!) : part.getAttribute('fill')
  )
}

function keyframes<T extends { at: number }>(loop: CSSKeyframesRule, parse: (at: number, css: string) => T): T[] {
  return ([...loop.cssRules] as CSSKeyframeRule[])
    .flatMap(frame =>
      frame.keyText.split(',').map(raw => {
        const token = raw.trim()
        return parse(token === 'from' ? 0 : token === 'to' ? 100 : Number(token.slice(0, -1)), frame.style.cssText)
      })
    )
    .toSorted((a, b) => a.at - b.at)
}

function listed(picture: Element, read: (part: Element) => string | null | undefined): string[] {
  return [...picture.querySelectorAll('g[class]')]
    .map(bird => [bird, ...bird.children].flatMap(part => [read(part), part.getAttribute('d')]).join(' '))
    .toSorted()
}

/**
 * Lists the `@keyframes` rules of the stylesheet whose text is `sheet`.
 */
const looped = (sheet: string): CSSKeyframesRule[] => held(sheet).filter(rule => 'name' in rule) as CSSKeyframesRule[]

function outlines(path: string): Point[][] {
  const [prefix, ...rings] = path.trim().split('M')
  if (prefix !== '' || rings.length === 0) throw new Error('Expected an SVG outline starting with M')
  return rings.map(ring => {
    const points: Point[] = []
    for (const line of ring.trim().replace(/[Zz]$/u, '').split('L')) {
      const values = line.trim().split(/\s*,\s*|\s+/u)
      if (values.length % 2 !== 0 || values.some(v => !/^[+-]?(?:\d+\.?\d*|\.\d+)(?:[Ee][+-]?\d+)?$/u.test(v))) {
        throw new Error(`Invalid SVG coordinate pairs in M${ring}`)
      }
      for (let i = 0; i < values.length; i += 2) points.push([Number(values[i]), Number(values[i + 1])])
    }
    if (points.length < 3) throw new Error(`Incomplete SVG outline M${ring}`)
    return points
  })
}

/**
 * Reads what the frame at one end of `loop` declares, writing each turn as the
 * angle from 0 to 360 degrees it leaves the bird at.
 */
function posed(end: keyof typeof ENDS, loop: CSSKeyframesRule): string {
  const frames = [...loop.cssRules] as CSSKeyframeRule[]
  const { style } = frames.find(({ keyText }) => keyText.split(',').some(key => ENDS[end].includes(key.trim())))!
  return style.cssText.replaceAll(/(?<=rotate\()[\d.-]+/gu, turned)
}

function rested(part: Element): string | null {
  if (!part.hasAttribute('class')) return part.getAttribute('fill')
  const transform = part.getAttribute('transform') ?? ''
  if (part.localName !== 'g') return `fill: ${part.getAttribute('fill')}; transform: ${transform};`
  const match = /^translate\(([\d.-]+) ([\d.-]+)\) rotate\(([\d.-]+)\)$/u.exec(transform)
  return match === null
    ? transform
    : `transform: translate(${match[1]}px,${match[2]}px)rotate(${turned(match[3]!)}deg);`
}

/**
 * Lists every moving bird of the nameplate whose text is `svg` from its static
 * reduced-motion attributes, matching the sorted shape of `flocked`.
 */
const settled = (svg: string): string[] => listed(drawn(svg).picture, rested)

function strays(picture: Element, sheet: string): string[] {
  const map = tracks(sheet)
  const fires = [...picture.querySelectorAll(':scope > path')].flatMap(p =>
    outlines(p.getAttribute('d')!).map(ring => bounded(ring))
  )
  return [...picture.querySelectorAll('g[class]')].flatMap(group => {
    const id = group.getAttribute('class')!
    const track = keyframes(map.get(id)!, (at, css) => {
      const m = /translate\(([\d.-]+)px,\s*([\d.-]+)px\)\s*rotate\(([\d.-]+)deg\)/u.exec(css)!
      return { at, deg: Number(m[3]), x: Number(m[1]), y: Number(m[2]) }
    })
    const parts = [...group.children].map(path => {
      const partId = path.getAttribute('class')
      const scales =
        partId === null
          ? [{ at: 0, scale: Number(/scale\(([\d.-]+)\)/u.exec(path.getAttribute('transform') ?? '')?.[1] ?? 1) }]
          : keyframes(map.get(partId)!, (at, css) => ({ at, scale: Number(/scale\(([\d.-]+)\)/u.exec(css)![1]) }))
      return { rings: outlines(path.getAttribute('d')!), scales }
    })
    if (parts.length === 0) parts.push({ rings: [[[0, 0]]], scales: [{ at: 0, scale: 1 }] })
    return parts.flatMap(({ rings, scales }) => {
      const stops = new Set([...track, ...scales].map(frame => frame.at))
      const poses = [...stops]
        .toSorted((a, b) => a - b)
        .map(at => {
          const [a, b, u] = bracket(at, track)
          const [s, t, v] = bracket(at, scales)
          return {
            at,
            deg: a.deg + (b.deg - a.deg) * u,
            scale: s.scale + (t.scale - s.scale) * v,
            x: a.x + (b.x - a.x) * u,
            y: a.y + (b.y - a.y) * u
          }
        })
      return rings.flatMap(ring => {
        const hit = firstViolation(poses, ring, fires)
        return hit === undefined ? [] : [`${id}@${hit}`]
      })
    })
  })
}

function tracks(sheet: string): Map<string, CSSKeyframesRule> {
  const loops = new Map(looped(sheet).map(loop => [loop.name, loop]))
  return new Map(
    styled(sheet).map(({ selectorText, style }) => [
      selectorText.slice(1),
      loops.get(style.getPropertyValue('animation').split(' ')[0]!)!
    ])
  )
}

const turned = (turn: string): string => (((Number(turn) % 360) + 360) % 360).toFixed(1)

it('reads comma and whitespace separators across every outline', () => {
  expect(outlines('M0,1L2 , 3L4 5ZM6,7 8,9 10,11Z')).toEqual([
    [
      [0, 1],
      [2, 3],
      [4, 5]
    ],
    [
      [6, 7],
      [8, 9],
      [10, 11]
    ]
  ])
})

it('rejects empty, incomplete, and unsupported outlines even after a valid ring', () => {
  expect(() => outlines('')).toThrow('Expected an SVG outline starting with M')
  expect(() => outlines('M0 0L1 0L1 1ZM1,2L3,4Z')).toThrow('Incomplete SVG outline')
  for (const ring of ['MZ', 'M1,2L3,4L5Z', 'M1,2L3,4Q5,6 7,8Z']) {
    expect(() => outlines(`M0 0L1 0L1 1Z${ring}`)).toThrow('Invalid SVG coordinate pairs')
  }
})

it('detects a brush with the fire between 35% and 35.5% of the loop', () => {
  const { picture, sheet } = drawn(light)
  const lowered = sheet
    .replace('translate(659.8px,46.5px)', 'translate(659.8px,60.4px)')
    .replace('translate(683.3px,49.9px)', 'translate(683.3px,60.4px)')
  expect(strays(picture, lowered)).toContainEqual(expect.stringMatching(/^p3s@35\.[0-4]\d*:fire$/u))
})

it('detects a rotating tip crossing the border between two safe poses', () => {
  const poses = [
    { at: 0, deg: -30, scale: 1, x: 14.5, y: 100 },
    { at: 0.5, deg: 150, scale: 1, x: 14.5, y: 100 }
  ]
  const [ring] = outlines('M-10,0L0,-1L0,1Z')
  expect(firstViolation(poses, ring!, [])).toMatch(/^0\.[0-4]\d*:border$/u)
})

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
    expect(settled(svg)).toEqual(flocked('first', svg))
  })

  it('draws outlines alone and loads nothing from outside', () => {
    const names = new Set([...picture.querySelectorAll('*')].map(node => node.localName))
    expect([...names].toSorted()).toEqual(['g', 'path', 'rect', 'style'])
    expect(svg).not.toMatch(/@font-face|@import|\bhref=|\burl\(|xml-stylesheet/u)
  })

  it('keeps an even 2 px non-scaling border around the viewport', () => {
    const border = [...picture.querySelectorAll('rect')].at(-1)!
    expect(picture.getAttribute('viewBox')).toBe('0 0 900 232')
    expect(border.getAttribute('width')).toBe('900')
    expect(border.getAttribute('height')).toBe('232')
    expect(border.getAttribute('fill')).toBe('none')
    expect(border.getAttribute('stroke')).toMatch(/^#[0-9a-f]{6}$/u)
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
    expect([...timings]).toEqual([expect.stringMatching(/^[\d.]+s linear infinite$/u)])
    expect(sheet).not.toMatch(/animation-timing-function/iu)
    expect(looped(sheet)).not.toHaveLength(0)
    expect(flocked('last', svg)).toEqual(flocked('first', svg))
  })

  it('keeps every bird clear of the fire and inside the border throughout the loop', () => {
    expect(picture.querySelectorAll(':scope > path')).not.toHaveLength(0)
    expect(picture.querySelectorAll('g[class] > path')).not.toHaveLength(0)
    expect(strays(picture, sheet)).toEqual([])
  })
})
