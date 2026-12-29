// @vitest-environment happy-dom
import { describe, expect, it } from 'vitest'

import readme from '../../.github/README.md?raw'
import { projectFacts } from '../../docs/.vitepress/lib/manifest.ts'
import source from '../../docs/.vitepress/lib/rendered/identity.json' with { type: 'json' }
import dark from '../../docs/pages/public/readme/nameplate-dark.svg?raw'
import light from '../../docs/pages/public/readme/nameplate-light.svg?raw'
import { held, styled } from './common/sheets.ts'

type Point = readonly [number, number]
type Polygon = { maxX: number; maxY: number; minX: number; minY: number; points: Point[] }
type Pose = { at: number; deg: number; x: number; y: number }

/**
 * Each end of a loop beside the selectors that name its frame, since happy-dom
 * rewrites a keyword standing alone as its percentage and leaves one in a list
 * as the sheet writes it.
 */
const ENDS = { first: ['from', '0%'], last: ['to', '100%'] }
const SAMPLES = 200
const VIEW = { height: 232, width: 900 }

function bounded(points: Point[]): Polygon {
  const [xs, ys] = [points.map(([x]) => x), points.map(([, y]) => y)]
  return { maxX: Math.max(...xs), maxY: Math.max(...ys), minX: Math.min(...xs), minY: Math.min(...ys), points }
}

function bracket<T extends { at: number }>(at: number, frames: T[]): [T, T, number] {
  const hi = frames.findIndex(frame => frame.at > at)
  if (hi === 0) return [frames[0]!, frames[0]!, 0]
  if (hi === -1) return [frames.at(-1)!, frames.at(-1)!, 0]
  const [start, end] = [frames[hi - 1]!, frames[hi]!]
  return [start, end, (at - start.at) / (end.at - start.at)]
}

const cross = (a: Point, b: Point, c: Point): number => (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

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

function inside(point: Point, ring: Point[]): boolean {
  const [px, py] = point
  let hit = false
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i, i += 1) {
    const [[xi, yi], [xj, yj]] = [ring[i]!, ring[j]!]
    if (yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi) + xi) hit = !hit
  }
  return hit
}

function intersects(a: Point, b: Point, c: Point, d: Point): boolean {
  const [d1, d2, d3, d4] = [cross(c, d, a), cross(c, d, b), cross(a, b, c), cross(a, b, d)]
  if (d1 * d2 < 0 && d3 * d4 < 0) return true
  return (
    (d1 === 0 && spans(c, d, a)) ||
    (d2 === 0 && spans(c, d, b)) ||
    (d3 === 0 && spans(a, b, c)) ||
    (d4 === 0 && spans(a, b, d))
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
  return path
    .split('M')
    .filter(Boolean)
    .map(seg => [...seg.matchAll(/([\d.-]+)\s+([\d.-]+)/gu)].map(m => [Number(m[1]), Number(m[2])] as const))
}

/**
 * Reports whether `bird` enters or crosses `fire`.
 */
function overlaps(bird: Polygon, fire: Polygon): boolean {
  if (bird.maxX < fire.minX || bird.minX > fire.maxX || bird.maxY < fire.minY || bird.minY > fire.maxY) return false
  if (bird.points.some(point => inside(point, fire.points))) return true
  if (bird.points.length < 2) return false
  return bird.points.some((a, i) => {
    const b = bird.points[(i + 1) % bird.points.length]!
    return fire.points.some((c, j) => intersects(a, b, c, fire.points[(j + 1) % fire.points.length]!))
  })
}

function placed(pose: Pose, ring: Point[], scale: number): Polygon {
  const [cos, sin] = [Math.cos((pose.deg * Math.PI) / 180), Math.sin((pose.deg * Math.PI) / 180)]
  return bounded(
    ring.map(([x, y]) => [pose.x + (x * cos - y * sin) * scale, pose.y + (x * sin + y * cos) * scale] as const)
  )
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

function spans(a: Point, b: Point, c: Point): boolean {
  const [minX, maxX] = a[0] < b[0] ? [a[0], b[0]] : [b[0], a[0]]
  const [minY, maxY] = a[1] < b[1] ? [a[1], b[1]] : [b[1], a[1]]
  return minX <= c[0] && c[0] <= maxX && minY <= c[1] && c[1] <= maxY
}

/**
 * Samples every animated group and bird outline across the loop, returning any
 * border or fire-clearance violations.
 */
function strays(picture: Element, sheet: string): string[] {
  const map = tracks(sheet)
  const fires = [...picture.querySelectorAll(':scope > path')].flatMap(p =>
    outlines(p.getAttribute('d')!).map(ring => bounded(ring))
  )
  const grid = Array.from({ length: SAMPLES + 1 }, (_, index) => (index * 100) / SAMPLES)
  const check = (tag: string, world: Polygon): string[] => [
    ...(world.minX <= 0 || world.maxX >= VIEW.width || world.minY <= 0 || world.maxY >= VIEW.height
      ? [`${tag}:border`]
      : []),
    ...(fires.some(fire => overlaps(world, fire)) ? [`${tag}:fire`] : [])
  ]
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
    const extra = parts.flatMap(part => part.scales.map(frame => frame.at))
    const times = [...new Set([...grid, ...track.map(frame => frame.at), ...extra])]
    return times.flatMap(at => {
      const [a, b, u] = bracket(at, track)
      const pose: Pose = { at, deg: a.deg + (b.deg - a.deg) * u, x: a.x + (b.x - a.x) * u, y: a.y + (b.y - a.y) * u }
      if (parts.length === 0) return check(`${id}@${at}`, bounded([[pose.x, pose.y]]))
      return parts.flatMap(part => {
        const [s0, s1, su] = bracket(at, part.scales)
        const scale = s0.scale + (s1.scale - s0.scale) * su
        return part.rings.flatMap(ring => check(`${id}@${at}`, placed(pose, ring, scale)))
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
    expect([...timings]).toEqual([expect.stringMatching(/ infinite$/u)])
    expect(looped(sheet)).not.toHaveLength(0)
    expect(flocked('last', svg)).toEqual(flocked('first', svg))
  })

  it('keeps every bird clear of the fire and inside the border throughout the loop', () => {
    expect(picture.querySelectorAll(':scope > path')).not.toHaveLength(0)
    expect(picture.querySelectorAll('g[class] > path')).not.toHaveLength(0)
    expect(strays(picture, sheet)).toEqual([])
  })
})
