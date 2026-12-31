// @vitest-environment happy-dom
import { type VueWrapper, mount } from '@vue/test-utils'
import { describe, expect, it } from 'vitest'
import type { VNode } from 'vue'

import { type Gauge, bowed, dial } from '../../../docs/.vitepress/theme/lookout-gauges.ts'

/**
 * A gauge of the flock's order reading 0.50, half of its scale.
 */
const READ: Gauge = { accent: 'ink', name: 'Order', note: 'No twin flown', share: 0.5, text: '0.50', unit: 'Fire' }

/**
 * A gauge of the fire's heat, which reads no value.
 */
const EMPTY: Gauge = { accent: 'ink', name: 'Heat', note: 'No fire data', text: '–', unit: 'MW' }

/**
 * Mounts what `drawn` draws.
 */
const shown = (drawn: VNode): VueWrapper => mount({ render: () => drawn })

/**
 * Counts the strokes `gauge` draws in its accent.
 */
const inked = (gauge: VueWrapper, mark: string): number =>
  gauge.findAll(mark).filter(each => each.attributes('stroke') === 'ink').length

describe('dial', () => {
  it('names a reading as a meter at its share of the scale, its unit spoken after it', () => {
    expect(shown(dial(READ)).attributes()).toMatchObject({
      'aria-label': 'Order',
      'aria-valuemax': '100',
      'aria-valuemin': '0',
      'aria-valuenow': '50',
      'aria-valuetext': '0.50 Fire',
      role: 'meter'
    })
  })

  it('fills its sweep and its ticks to the share read and stands its needle there', () => {
    const gauge = shown(dial(READ))
    expect([inked(gauge, 'path'), inked(gauge, 'line')]).toEqual([1, 11])
    expect(gauge.get('polygon').attributes('transform')).toBe('rotate(0 58 59)')
  })

  it.each([
    { share: 0, sweeps: 0, ticks: 1, turn: -120 },
    { share: 1.4, sweeps: 1, ticks: 21, turn: 120 }
  ])('holds a share of $share to its scale, its needle turned $turn degrees', ({ share, sweeps, ticks, turn }) => {
    const gauge = shown(dial({ ...READ, share }))
    expect([inked(gauge, 'path'), inked(gauge, 'line')]).toEqual([sweeps, ticks])
    expect(gauge.get('polygon').attributes('transform')).toBe(`rotate(${turn} 58 59)`)
  })

  it('stands bare where no value is read, saying why in place of a reading', () => {
    const gauge = shown(dial(EMPTY))
    expect(gauge.attributes()).toMatchObject({ 'aria-label': 'Heat: No fire data', role: 'img' })
    expect([inked(gauge, 'path'), inked(gauge, 'line'), gauge.find('polygon').exists()]).toEqual([0, 0, false])
    expect(gauge.findAll('text').map(text => text.text())).toEqual(['–', 'MW'])
    expect(gauge.findAll('.lookout-label').map(label => label.text())).toEqual(['Heat', 'No fire data'])
  })
})

describe('bowed', () => {
  it('names a reading as a meter and fills its arc to the share read, a dot at its end', () => {
    const gauge = shown(bowed(READ, '60 m'))
    expect(gauge.attributes()).toMatchObject({ 'aria-valuenow': '50', 'aria-valuetext': '0.50 Fire', role: 'meter' })
    expect([inked(gauge, 'path'), inked(gauge, 'circle')]).toEqual([1, 1])
    expect(gauge.findAll('text').map(text => text.text())).toEqual(['0', '60 m'])
  })

  it('stands bare where no value is read, saying why beneath its scale', () => {
    const gauge = shown(bowed(EMPTY, '100%'))
    expect(gauge.attributes()).toMatchObject({ 'aria-label': 'Heat: No fire data', role: 'img' })
    expect([inked(gauge, 'path'), inked(gauge, 'circle')]).toEqual([0, 0])
    expect(gauge.findAll('.lookout-label').map(label => label.text())).toEqual(['Heat', 'No fire data'])
    expect(gauge.get('.lookout-value').text()).toBe('–')
  })
})
