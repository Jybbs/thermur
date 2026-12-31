// @vitest-environment happy-dom
import { Radios, pause } from '@thermur/kit'
import { type DOMWrapper, type VueWrapper, flushPromises } from '@vue/test-utils'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { PLUME } from '../../../docs/.vitepress/lib/lookout/blaze.ts'
import { SHAPE } from '../../../docs/.vitepress/lib/lookout/crest.ts'
import { DRONES } from '../../../docs/.vitepress/lib/lookout/flocks.ts'
import model from '../../../docs/.vitepress/lib/rendered/composite.json' with { type: 'json' }
import { fired, lit, mounted, slider, timed, waiting, watched } from '../common/bench.ts'
import { RELEASED } from '../common/browser.ts'
import { lined } from '../common/lookout.ts'

/**
 * The sliders shaping the plume, each the measure it sets under its name.
 */
const SHAPERS = { 'Lateral lean': 'lean_deg', 'Plume breadth': 'breadth_m', 'Plume height': 'height_m' } as const

/**
 * Leaves the Lookout over the fire it opens on, once it has drawn what it
 * holds.
 */
const burning = (widget: VueWrapper): Promise<void> => widget.vm.$nextTick()

/**
 * The air the flock flies in, each with what sets it, the name the bench reads
 * the flock's order under, and what each slider speaks after its measure.
 */
const AIRS = [
  { air: 'clear air', set: fired, unit: 'Clear', unset: ', no fire set' },
  { air: 'a set fire', set: burning, unit: 'Fire', unset: '' }
] as const

/**
 * Finds the key of the bench named `name`.
 */
const key = (widget: VueWrapper, name: string): DOMWrapper<HTMLButtonElement> =>
  widget.findAll<HTMLButtonElement>('.lookout-key').find(each => each.text() === name)!

/**
 * Reads the value each slider shaping the plume shows beside its name.
 */
const shaped = (widget: VueWrapper): string[] =>
  widget.findAll('.lookout-shaper').map(shaper => shaper.get('.lookout-pair').text())

/**
 * Reads how a gauge names itself to assistive technology.
 */
const gauged = (widget: VueWrapper, selector: string): Record<string, string | undefined>[] =>
  widget.findAll(selector).map(gauge => ({ label: gauge.attributes('aria-label'), role: gauge.attributes('role') }))

afterEach(() => {
  delete document.documentElement.dataset.paused
  window.history.replaceState(null, '', '/')
  vi.unstubAllGlobals()
})

describe('the Plume Bench', () => {
  it('names itself and reads the plume’s height and breadth over the fire it opens on, then clear air', async () => {
    const { widget } = await mounted()
    const head = (): string => widget.get('.lookout-bench > .lookout-pair > span').text()
    expect(widget.get('.lookout-bench').attributes('aria-label')).toBe('Plume bench')
    expect(head()).toBe(`Plume benchH ${PLUME.height_m} m · W ${PLUME.breadth_m} m`)
    await fired(widget)
    expect(head()).toBe('Plume benchClear air')
  })
})

describe('the bench’s sliders', () => {
  it.each(Object.entries(SHAPERS))('holds %s to the bounds and the step of the plume’s %s', async (name, measure) => {
    const { widget } = await mounted()
    const { max, min, step, value } = slider(widget, name).props() as Record<string, number>
    expect({ max, min, step, value }).toEqual({ ...SHAPE[measure], value: PLUME[measure] })
  })

  it('stands a set plume at the shape a fire opens in, and one put out at no height and no breadth', async () => {
    const { widget } = await mounted()
    expect(shaped(widget)).toEqual([
      `Plume height${PLUME.height_m} m`,
      `Plume breadth${PLUME.breadth_m} m`,
      `Lateral lean+${PLUME.lean_deg}°`
    ])
    await fired(widget)
    expect(shaped(widget)).toEqual(['Plume height0 m', 'Plume breadth0 m', `Lateral lean+${PLUME.lean_deg}°`])
  })

  it.each(AIRS)('speaks each measure of the plume with “$unset” after it in $air', async ({ set, unset }) => {
    const { widget } = await mounted()
    await set(widget)
    expect(widget.findAll('.lookout-shaper [role=slider]').map(thumb => thumb.attributes('aria-valuetext'))).toEqual([
      `${PLUME.height_m} meters${unset}`,
      `${PLUME.breadth_m} meters${unset}`,
      `${PLUME.lean_deg} degrees${unset}`
    ])
  })

  it('sets the fire by flying the flock again where a slider moves in clear air', async () => {
    const { asked, widget } = await watched()
    await fired(widget)
    slider(widget, 'Plume breadth').vm.$emit('change', 440.4)
    await flushPromises()
    const burnt = `/flight?drones=${DRONES.start}&fire=1`
    expect(asked).toEqual([burnt, `/flight?drones=${DRONES.start}`, burnt])
    expect([lit(widget), shaped(widget)[1]]).toEqual([true, 'Plume breadth440 m'])
  })

  it('shapes the plume of a set fire with the flight left playing, the diamond moving with its height', async () => {
    const { asked, widget } = await watched()
    slider(widget, 'Plume height').vm.$emit('change', 900)
    slider(widget, 'Lateral lean').vm.$emit('change', -10)
    await flushPromises()
    expect(asked).toHaveLength(1)
    expect(shaped(widget)).toEqual(['Plume height900 m', `Plume breadth${PLUME.breadth_m} m`, 'Lateral lean−10°'])
    expect(widget.get('.lookout-pin').text()).toBe('900 m · −10°')
  })
})

describe('the bench’s speeds', () => {
  it('offers the flight at its own speed, twice, and four times as fast, twice to begin with', async () => {
    const { widget } = await mounted()
    const speeds = widget.getComponent(Radios)
    expect(speeds.findAll('.kit-radios-item').map(item => item.text())).toEqual(['1×', '2×', '4×'])
    expect(speeds.props()).toMatchObject({ label: 'Playback speed', value: '2' })
  })

  it('plays the flight on at the speed picked, with no flight flown again', async () => {
    const { asked, widget } = await watched()
    widget.getComponent(Radios).vm.$emit('change', '4')
    await flushPromises()
    expect(widget.getComponent(Radios).props('value')).toBe('4')
    expect(asked).toHaveLength(1)
  })
})

describe('the bench’s keys', () => {
  it('carries Updrafts, Neighbors, Twin, and Replay', async () => {
    const { widget } = await mounted()
    expect(widget.findAll('.lookout-key').map(each => each.text())).toEqual(['Updrafts', 'Neighbors', 'Twin', 'Replay'])
  })

  it('holds Twin off and inert with its reason in its title while the flock reads no heat', async () => {
    const { widget } = await mounted()
    const held = key(widget, 'Twin')
    await held.trigger('click')
    expect(held.attributes()).toMatchObject({
      'aria-disabled': 'true',
      'aria-pressed': 'false',
      title: 'Waits on the heat the flock does not read yet'
    })
    expect(held.element.getAnimations()).toEqual([])
  })

  it('flies the flight again from its start at Replay, the fire and the size kept', async () => {
    const { asked, widget } = await watched()
    await key(widget, 'Replay').trigger('click')
    await flushPromises()
    const burnt = `/flight?drones=${DRONES.start}&fire=1`
    expect(asked).toEqual([burnt, burnt])
    expect([lit(widget), timed(widget)]).toEqual([true, '0.5'])
  })
})

describe('the bench’s Updrafts key', () => {
  it('is on to begin with, and hides and shows the updraft arrows at each press', async () => {
    const { widget } = await mounted()
    const updrafts = key(widget, 'Updrafts')
    const open = updrafts.attributes('aria-pressed')
    await updrafts.trigger('click')
    const hidden = updrafts.attributes('aria-pressed')
    await updrafts.trigger('click')
    expect([open, hidden, updrafts.attributes('aria-pressed')]).toEqual(['true', 'false', 'true'])
    expect(updrafts.attributes('aria-disabled')).toBeUndefined()
  })

  it('draws nine arrows up the plume of a set fire, each a shaft and a head', async () => {
    const { stand, widget } = await mounted(true)
    const updrafts = key(widget, 'Updrafts').element
    const hidden = lined(stand, () => updrafts.click())
    await widget.vm.$nextTick()
    const shown = lined(stand, () => updrafts.click())
    expect(shown - hidden).toBe(27)
  })
})

describe('the bench’s Neighbors key', () => {
  it('shows and hides the neighbor lines over a flight flown in the page', async () => {
    const { widget } = await mounted()
    const neighbors = key(widget, 'Neighbors')
    const closed = neighbors.attributes('aria-pressed')
    await neighbors.trigger('click')
    const shown = neighbors.attributes('aria-pressed')
    await neighbors.trigger('click')
    expect([closed, shown, neighbors.attributes('aria-pressed')]).toEqual(['false', 'true', 'false'])
    expect(neighbors.attributes('aria-disabled')).toBeUndefined()
  })

  it.for([
    { paused: false, reduced: true, still: 'for a reader who prefers reduced motion' },
    { paused: true, reduced: false, still: 'on a page paused before the first step' }
  ])('draws a line to each flockmate $still, the flight standing at its start', async ({ paused, reduced }) => {
    pause(paused)
    const { stand, widget } = await mounted(reduced)
    const neighbors = key(widget, 'Neighbors').element
    const shown = lined(stand, () => neighbors.click())
    await widget.vm.$nextTick()
    const hidden = lined(stand, () => neighbors.click())
    expect([timed(widget), shown - hidden]).toEqual(['0.0', model.plan.neighbors])
  })

  it('holds Neighbors inert with its reason in its title over a flight `thermur watch` serves', async () => {
    const { widget } = await watched()
    const neighbors = key(widget, 'Neighbors')
    await neighbors.trigger('click')
    expect(neighbors.attributes()).toMatchObject({
      'aria-disabled': 'true',
      'aria-pressed': 'false',
      title: 'Shown on a flight flown in the page'
    })
  })
})

describe('the bench’s gauges', () => {
  it.each(AIRS)('reads the flock’s order from the flight, under “$unit” in $air', async ({ set, unit }) => {
    const { widget } = await mounted()
    await set(widget)
    const order = widget.get('.lookout-dial[role=meter]')
    expect(order.attributes('aria-label')).toBe('Order')
    expect(order.attributes('aria-valuetext')).toMatch(new RegExp(`^[01]\\.\\d\\d ${unit}$`, 'u'))
  })

  it.each(AIRS)('stands every gauge the fire’s heat or a twin would move at rest, in $air', async ({ set }) => {
    const { widget } = await mounted()
    await set(widget)
    expect(gauged(widget, '.lookout-dial[role=img], .lookout-bow')).toEqual([
      { label: 'Heat: no reading', role: 'img' },
      { label: 'Peak ΔT: no reading', role: 'img' },
      { label: 'Heated: no reading', role: 'img' },
      { label: 'Apart: no reading', role: 'img' }
    ])
  })

  it('reads the scale under Heat and Peak ΔT, and “Twin off” under Order and beside Apart', async () => {
    const { widget } = await mounted()
    expect(widget.findAll('.lookout-dial > .lookout-label:last-child').map(under => under.text())).toEqual([
      '0–1.8k MW',
      '0–45 K',
      'Twin off'
    ])
    expect(widget.findAll('.lookout-bow .lookout-value').map(value => value.text())).toEqual(['–', 'Twin off'])
  })

  it('reads a dash for the flock’s order and its time before a flight is in place', () => {
    const widget = waiting()
    expect(gauged(widget, '.lookout-dial').at(-1)).toEqual({ label: 'Order: no reading', role: 'img' })
    expect(widget.findAll('.lookout-dial-value').map(value => value.text())).toEqual(['–', '–', '–'])
    expect(widget.get('.lookout-response .lookout-value').text()).toBe('Time – s')
  })
})

describe('the bench’s press motion', () => {
  it('squashes a pressed key and springs it back', async () => {
    const { widget } = await mounted()
    await fired(widget)
    expect(widget.get('.lookout-fire').element.getAnimations()).toHaveLength(1)
    expect(widget.findAll('.lookout-flood > i')).toHaveLength(1)
  })

  it('stands still for a reader who prefers reduced motion', async () => {
    const { widget } = await mounted(true)
    await fired(widget)
    expect([lit(widget), widget.get('.lookout-fire').element.getAnimations().length]).toEqual([false, 0])
  })

  it('ends what a press still plays once the page’s pause turns on', async () => {
    const { stand, widget } = await mounted()
    await fired(widget)
    pause(true)
    stand.mutate('data-paused')
    await flushPromises()
    expect(widget.get('.lookout-fire').element.getAnimations()).toEqual([])
    expect(widget.findAll('.lookout-flood > i')).toEqual([])
  })

  it('ends what a press still plays and holds nothing once it unmounts', async () => {
    const { stand, widget } = await mounted()
    await fired(widget)
    const capsule = widget.get('.lookout-fire').element
    widget.unmount()
    expect(capsule.getAnimations()).toEqual([])
    expect(stand.held()).toEqual(RELEASED)
  })
})
