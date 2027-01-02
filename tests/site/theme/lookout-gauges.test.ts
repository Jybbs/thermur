// @vitest-environment happy-dom
import { type VueWrapper, mount } from '@vue/test-utils'
import { describe, expect, it } from 'vitest'
import type { VNode } from 'vue'

import { type Gauge, bowed, dial } from '../../../docs/.vitepress/theme/lookout-gauges.ts'

/**
 * A gauge of the flock's order reading 0.50, half of its scale.
 */
const READ: Gauge = { accent: 'ink', name: 'Order', share: 0.5, text: '0.50', unit: 'Fire' }

/**
 * A gauge of the fire's heat, which reads no value.
 */
const EMPTY: Gauge = { accent: 'ink', name: 'Heat', text: '–', unit: 'MW' }

/**
 * Mounts what `drawn` draws.
 */
const shown = (drawn: VNode): VueWrapper => mount({ render: () => drawn })

/**
 * Counts the marks `gauge` strokes in `stroke`, its accent unless given.
 */
const inked = (gauge: VueWrapper, mark: string, stroke = 'ink'): number =>
  gauge.findAll(mark).filter(each => each.attributes('stroke') === stroke).length

/**
 * Reads the style a dial's needle is turned by.
 */
const turned = (gauge: VueWrapper): string | undefined => gauge.get('.lookout-needle').attributes('style')

describe('dial', () => {
  it('names a reading as a meter at its share of the scale, its unit spoken after it', () => {
    expect(shown(dial(READ, 'Twin off')).attributes()).toMatchObject({
      'aria-label': 'Order',
      'aria-valuemax': '100',
      'aria-valuemin': '0',
      'aria-valuenow': '50',
      'aria-valuetext': '0.50 Fire',
      role: 'meter'
    })
  })

  it('fills its sweep and its ticks to the share read and stands its needle there', () => {
    const gauge = shown(dial(READ, 'Twin off'))
    expect([inked(gauge, 'path'), inked(gauge, 'line')]).toEqual([1, 11])
    expect(turned(gauge)).toContain('rotate(0.0deg)')
  })

  it.each([
    { share: 0, sweeps: 0, ticks: 1, turn: '-120.0' },
    { share: 1.4, sweeps: 1, ticks: 21, turn: '120.0' }
  ])('holds a share of $share to its scale, its needle turned $turn degrees', ({ share, sweeps, ticks, turn }) => {
    const gauge = shown(dial({ ...READ, share }, 'Twin off'))
    expect([inked(gauge, 'path'), inked(gauge, 'line')]).toEqual([sweeps, ticks])
    expect(turned(gauge)).toContain(`rotate(${turn}deg)`)
  })

  it.each([
    { arcs: 1, gauge: { ...EMPTY, redline: 0.75 }, ticks: 6, zone: 'a red zone over the last quarter of its scale' },
    { arcs: 0, gauge: EMPTY, ticks: 0, zone: 'no red zone where it names none' }
  ])('draws $zone', ({ arcs, gauge, ticks }) => {
    const drawn = shown(dial(gauge, '0–1.8k MW'))
    const zone = 'var(--lookout-redline)'
    expect([inked(drawn, 'path', zone), inked(drawn, 'line', zone)]).toEqual([arcs, ticks])
  })

  it('stands at rest where no value is read, its needle at zero over the line under it', () => {
    const gauge = shown(dial(EMPTY, '0–1.8k MW'))
    expect(gauge.attributes()).toMatchObject({ 'aria-label': 'Heat: no reading', role: 'img' })
    expect([inked(gauge, 'path'), inked(gauge, 'line')]).toEqual([0, 1])
    expect(turned(gauge)).toContain('rotate(-120.0deg)')
    expect(gauge.findAll('text').map(text => text.text())).toEqual(['–', 'MW'])
    expect(gauge.findAll('.lookout-label').map(label => label.text())).toEqual(['Heat', '0–1.8k MW'])
  })
})

describe('bowed', () => {
  it('names a reading as a meter and fills its arc to the share read, a dot at its end', () => {
    const gauge = shown(bowed(READ, '60 m'))
    expect(gauge.attributes()).toMatchObject({ 'aria-valuenow': '50', 'aria-valuetext': '0.50 Fire', role: 'meter' })
    expect([inked(gauge, 'path'), inked(gauge, 'circle')]).toEqual([1, 1])
    expect(gauge.findAll('text').map(text => text.text())).toEqual(['0', '60 m'])
  })

  it('stands at rest where no value is read, its arc bare and its dot at zero', () => {
    const gauge = shown(bowed(EMPTY, '100%'))
    expect(gauge.attributes()).toMatchObject({ 'aria-label': 'Heat: no reading', role: 'img' })
    expect([inked(gauge, 'path'), inked(gauge, 'circle')]).toEqual([0, 1])
    expect(gauge.get('circle').attributes()).toMatchObject({ cx: '37.89', cy: '29' })
    expect(gauge.findAll('.lookout-label').map(label => label.text())).toEqual(['Heat'])
    expect(gauge.get('.lookout-value').text()).toBe('–')
  })
})
