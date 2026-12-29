// @vitest-environment happy-dom
import { afterEach, describe, expect, it, vi } from 'vitest'

import * as measured from '../../../../docs/.vitepress/lib/rules/measured.ts'
import RulesReach from '../../../../docs/.vitepress/theme/rules/reach.ts'
import { RELEASED } from '../../common/browser.ts'
import { type Charted, arcs, barsOf, centerOf, charted, roomAfter, xsOf } from '../../common/rules.ts'

/** Two rules on 20° and 90° turns, the second turning past the first drone on both. */
const PAST: readonly measured.Rule[] = [
  {
    color: '#bb7733',
    label: 'Within',
    points: [
      { error: null, given: 20, mean: 0.5 },
      { error: null, given: 90, mean: null }
    ],
    short: 'Within'
  },
  {
    color: '#5069ad',
    label: 'Past',
    points: [
      { error: 0.2, given: 20, mean: 2 },
      { error: 0.1, given: 90, mean: 1.5 }
    ],
    short: 'Past'
  }
]

/** The heading chart drawn for `rules`. */
function pastChart(rules: readonly measured.Rule[] = PAST): Charted {
  vi.spyOn(measured, 'rulesOf').mockReturnValueOnce([...rules])
  return charted(RulesReach, 672)
}

/** Reads the first ring's inner and past error-band path attributes. */
const bands = ({ host }: Charted): (string | null)[] =>
  [2, 4].map(at => host.querySelector('g.rules-fade')!.querySelectorAll('path')[at]!.getAttribute('d'))

/** Reads the words of every line of text in the chart. */
const words = ({ host }: Charted): string[] => [...host.querySelectorAll('text')].map(text => text.textContent)

/** Reads each rule's angle beside the share of the turn it reaches. */
const readings = (chart: Charted): string[] => words(chart).filter(line => /^\d+\.\d°$|^—$|^of /u.test(line))

/** Finds the radios standing over the stops on the dial's rim, one per turn. */
const knobs = ({ host }: Charted): HTMLInputElement[] => [
  ...host.querySelectorAll<HTMLInputElement>('input[type=radio]')
]

/** Reads which stops drawn on the rim show their dot. */
const dots = ({ host }: Charted): (string | undefined)[] =>
  [...host.querySelectorAll<SVGElement>('.rules-knob')].map(knob => knob.dataset.on)

const AT_20 = [
  '1.0°',
  'of 20° · 5.0% ± 1.4',
  '0.5°',
  'of 20° · 2.5% ± 1.0',
  '0.9°',
  'of 20° · 4.4% ± 2.7',
  '0.5°',
  'of 20° · 2.3% ± 0.9',
  '1.6°',
  'of 20° · 7.9% ± 4.1',
  '3.5°',
  'of 20° · 17.4% ± 6.5'
]

const AT_90 = [
  '5.1°',
  'of 90° · 5.6% ± 1.4',
  '2.7°',
  'of 90° · 3.0% ± 1.8',
  '6.7°',
  'of 90° · 7.4% ± 3.9',
  '2.7°',
  'of 90° · 3.0% ± 1.8',
  '8.9°',
  'of 90° · 9.9% ± 3.7',
  '18.7°',
  'of 90° · 20.8% ± 7.2'
]

afterEach(() => {
  document.documentElement.style.removeProperty('--th-settle')
})

describe('the heading chart', () => {
  it('reads each rule’s reach at the smallest turn, named in full beside a wide dial', () => {
    const chart = charted(RulesReach, 1024)
    expect(words(chart)).toEqual(
      expect.arrayContaining([
        'Consensus, the default',
        'Overdamped limit',
        'Inertial spin',
        'Delayed',
        'Nonmutual',
        'Quartic'
      ])
    )
    expect(readings(chart)).toEqual(AT_20)
    expect(knobs(chart).map(knob => knob.checked)).toEqual([true, false])
    expect(dots(chart)).toEqual(['true', 'false'])
  })

  it.for([1024, 672, 390])('leaves 16 px between each angle and the next words on its line at %i px', width => {
    const chart = charted(RulesReach, width)
    const texts = [...chart.host.querySelectorAll('text')]
    const angles = texts.filter(text => /^\d+\.\d°$/u.test(text.textContent))
    expect(angles).toHaveLength(6)
    expect(angles.map(angle => roomAfter(angle, texts)).filter(room => room < 16)).toStrictEqual([])
  })

  it('sets the shorter names beside each angle between the narrow and the wide widths', () => {
    const chart = charted(RulesReach, 672)
    expect(words(chart)).toEqual(
      expect.arrayContaining(['Consensus', 'Overdamped', 'Inertial spin', 'Delayed', 'Nonmutual', 'Quartic'])
    )
    expect(words(chart)).not.toContain('Consensus, the default')
  })

  it('sets the shorter names under the dial on a narrow column', () => {
    const chart = charted(RulesReach, 672)
    chart.widen(390)
    expect(words(chart)).toEqual(
      expect.arrayContaining(['Consensus', 'Overdamped', 'Inertial spin', 'Delayed', 'Nonmutual', 'Quartic'])
    )
    expect(chart.host.querySelector('svg')!.getAttribute('width')).toBe('390')
  })
})

describe('the stops on the dial’s rim', () => {
  it('sweeps to the turn picked on the rim, reading each rule’s reach of it', async () => {
    const chart = charted(RulesReach, 672)
    knobs(chart)[1]!.click()
    await chart.widget.vm.$nextTick()
    expect(readings(chart)).toEqual(AT_90)
    expect(knobs(chart).map(knob => knob.checked)).toEqual([false, true])
    expect(dots(chart)).toEqual(['false', 'true'])
  })

  it('names the group of radios and each radio for its turn, one name shared so the arrow keys move between them', () => {
    const chart = charted(RulesReach, 672)
    const group = chart.host.querySelector('[role=radiogroup]')!
    expect(document.querySelector(`[id="${group.getAttribute('aria-labelledby')!}"]`)?.textContent).toBe(
      'The first drone turns'
    )
    expect([...chart.host.querySelectorAll('.kit-radios-item')].map(item => item.textContent)).toEqual(['20°', '90°'])
    expect(new Set(knobs(chart).map(knob => knob.name)).size).toBe(1)
  })

  it('sets the caption over the radios as every control’s label is set', () => {
    const chart = charted(RulesReach, 672)
    const caption = [...chart.host.querySelectorAll('text')].find(text => text.textContent === 'THE FIRST DRONE TURNS')!
    expect(caption).toSetAsControlLabel()
  })

  it('stands each radio over its stop on the rim, again at each width', async () => {
    const chart = charted(RulesReach, 672)
    await chart.widget.vm.$nextTick()
    const places = (): string[] =>
      [...chart.host.querySelectorAll<HTMLElement>('.kit-radios-item')].map(
        item => `${item.style.left} ${item.style.top}`
      )
    const wide = places()
    chart.widen(390)
    await chart.widget.vm.$nextTick()
    expect(wide.filter(place => !/^[\d.]+px [\d.]+px$/u.test(place))).toStrictEqual([])
    expect(places()).not.toEqual(wide)
  })
})

describe('the rings', () => {
  it('lifts the rule under the pointer over the others', () => {
    const chart = charted(RulesReach, 672)
    const groups = [...chart.host.querySelectorAll<SVGElement>('g.rules-fade')]
    const opacity = (): string[] => groups.map(group => group.style.getPropertyValue('opacity'))
    groups[2]!.dispatchEvent(new Event('pointerenter'))
    expect(opacity()).toEqual(['0.3', '0.3', '1', '1', '0.3', '0.3', '0.3', '0.3', '0.3', '0.3', '0.3', '0.3'])
    groups[3]!.dispatchEvent(new Event('pointerleave'))
    expect(new Set(opacity())).toEqual(new Set(['1']))
  })

  it.for([0, 1])(
    'draws every measured ring inside the dial’s quarter on stop %i, none turning past the first drone',
    stop => {
      const chart = charted(RulesReach, 672)
      knobs(chart)[stop]!.dispatchEvent(new Event('click'))
      expect(Math.min(...xsOf(chart))).toBeGreaterThanOrEqual(centerOf(chart) - 1e-6)
      expect(arcs(chart).map(([, past]) => past)).toEqual(['', '', '', '', '', ''])
    }
  )

  it.for([0, 1])('holds each bar’s whisker inside the chart on stop %i', stop => {
    const chart = charted(RulesReach, 672)
    knobs(chart)[stop]!.dispatchEvent(new Event('click'))
    const width = Number(chart.host.querySelector('svg')!.getAttribute('width'))
    const ends = [...chart.host.querySelectorAll('line')]
      .flatMap(line => [line.getAttribute('x1'), line.getAttribute('x2')])
      .map(Number)
    expect(Math.max(...ends)).toBeLessThanOrEqual(width)
  })
})

describe('the ring sweep', () => {
  it('staggers the rings over the theme’s settling time, outer first', () => {
    document.documentElement.style.setProperty('--th-settle', '240ms')
    vi.spyOn(performance, 'now').mockReturnValue(0)
    const chart = pastChart()
    chart.stand.frames.run(1, 300)
    const [outer, inner] = readings(chart).filter(line => line.endsWith('°'))
    expect(Number(outer!.slice(0, -1)) / 10).toBeGreaterThan(Number(inner!.slice(0, -1)) / 40)
    chart.stand.frames.run(20, 400)
    expect(readings(chart).filter(line => line.endsWith('°'))).toEqual(['10.0°', '40.0°'])
  })

  it('leaves no listener, observer, or frame behind once it unmounts mid-sweep', () => {
    document.documentElement.style.setProperty('--th-settle', '240ms')
    const chart = charted(RulesReach, 672)
    knobs(chart)[1]!.click()
    chart.stand.frames.run(2)
    chart.widget.unmount()
    expect(chart.stand.held()).toEqual(RELEASED)
  })
})

describe('the rings past the first drone’s turn', () => {
  it('clears a missing turn without plotting a zero', () => {
    const chart = pastChart()
    knobs(chart)[1]!.click()
    const whiskers = [...chart.host.querySelectorAll('g.rules-fade line')]
    expect(readings(chart)).toEqual(['—', '135.0°', 'of 90° · 150.0% ± 10.0'])
    expect(arcs(chart)[0]).toEqual(['', ''])
    expect(whiskers[0]!.previousElementSibling!.getAttribute('width')).toBe('0')
    expect(whiskers.map(line => line.getAttribute('visibility'))).toEqual(['hidden', 'visible'])
  })

  it('shows the mean alone where only one seed measured the turn', () => {
    const chart = pastChart()
    expect(readings(chart)).toContain('of 20° · 50.0%')
    const whiskers = [...chart.host.querySelectorAll('g.rules-fade line')]
    expect(whiskers.map(line => line.getAttribute('visibility'))).toEqual(['hidden', 'visible'])
    expect(bands(chart)).toEqual(['', ''])
    const points = PAST[1]!.points.map(({ given, mean }) => ({ error: null, given, mean }))
    const beyond = pastChart([{ ...PAST[1]!, points }])
    expect(bands(beyond)).toEqual(['', ''])
    beyond.widget.unmount()
  })

  it('draws a lighter ring past the first drone’s turn, on a frame running past the vertical', () => {
    const chart = pastChart()
    const [within, past] = arcs(chart)
    expect(within).toEqual([expect.stringMatching(/^M/u), ''])
    expect(past![1]).toMatch(/^M/u)
    expect(Math.min(...xsOf(chart))).toBeLessThan(centerOf(chart))
    const [whole, bar] = barsOf(chart, '#5069ad')
    expect(whole).toBeGreaterThan(0)
    expect(bar).toBe(whole)
  })
})

describe('take A of the heading chart', () => {
  it('draws the lighter band, the frame, and a disc under each stop past the first drone’s turn', () => {
    const chart = pastChart()
    const svg = chart.host.querySelector('svg')!
    const own = (name: string): Element[] => [...svg.children].filter(node => node.localName === name)
    const past = [...chart.host.querySelectorAll('g.rules-fade')].findLast(group => group.querySelector('path'))!
    const [, , , pastArc, pastBand] = [...past.querySelectorAll('path')]
    expect(pastBand!.getAttribute('d')).toMatch(/^M/u)
    expect(Number((pastArc as SVGElement).style.opacity)).toBe(0.4)
    expect(Number(own('path')[0]!.getAttribute('d')!.split(' ').at(-1)!.split(',')[0])).toBeLessThan(centerOf(chart))
    expect(own('line')).toHaveLength(6)
    expect(own('circle')).toHaveLength(2)
  })

  it.for([
    [1024, 56],
    [672, 40]
  ] as const)('sets the readings in a column as wide as the dial at %i px', ([width, gutter]) => {
    const chart = charted(RulesReach, width)
    const tracks = [...chart.host.querySelectorAll('rect')].filter(rect => rect.style.opacity === '0.15')
    expect(tracks).toHaveLength(6)
    expect(tracks.map(track => Number(track.getAttribute('width')))).toStrictEqual(
      tracks.map(track => Number(track.getAttribute('x')) - gutter)
    )
  })

  it('fills half the chart with the dial where its radius stays under the cap', () => {
    const chart = charted(RulesReach, 672)
    const tracks = [...chart.host.querySelectorAll('rect')].filter(rect => rect.style.opacity === '0.15')
    expect(tracks).toHaveLength(6)
    const ends = tracks.map(track => Number(track.getAttribute('x')) + Number(track.getAttribute('width')))
    expect(ends.filter(end => end <= 672 - 4)).toStrictEqual([])
  })
})
