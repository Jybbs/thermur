// @vitest-environment happy-dom
import { Radios, pause } from '@thermur/kit'
import { type VueWrapper, flushPromises } from '@vue/test-utils'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { PLUME, leaned, shaped } from '../../../docs/.vitepress/lib/lookout/crest.ts'
import { OPENING } from '../../../docs/.vitepress/lib/lookout/flight.ts'
import { DRONES } from '../../../docs/.vitepress/lib/lookout/flocks.ts'
import model from '../../../docs/.vitepress/lib/rendered/composite.json' with { type: 'json' }
import { OPEN, fired, gauged, key, lit, mounted, slider, timed, waiting, watched } from '../common/bench.ts'
import { RELEASED } from '../common/browser.ts'
import { WATCHED, lined } from '../common/lookout.ts'

/**
 * The sliders shaping the plume, each with the hundredths it runs between and
 * steps by, and where it stands over the plume a fire opens in.
 */
const SHAPERS = [
  { max: 92, min: 12, name: 'Plume height', step: 1, value: 66 },
  { max: 175, min: 55, name: 'Plume breadth', step: 5, value: 100 },
  { max: 90, min: 10, name: 'Lateral lean', step: 1, value: 60 }
] as const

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
 * Reads the value each slider shaping the plume shows beside its name.
 */
const measured = (widget: VueWrapper): string[] =>
  widget.findAll('.lookout-shaper').map(shaper => shaper.get('.lookout-pair').text())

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
    expect(head()).toBe(`Plume benchH ${OPEN.height_m} m · W ${OPEN.breadth_m} m`)
    await fired(widget)
    expect(head()).toBe('Plume benchClear air')
  })

  it('reads a dash for the plume’s height and breadth before a flight is in place', () => {
    expect(waiting().get('.lookout-bench > .lookout-pair > span').text()).toBe('Plume benchH – m · W – m')
  })
})

describe('the bench’s sliders', () => {
  it.each(SHAPERS)(
    'runs $name from $min to $max by $step, at $value over the plume a fire opens in',
    async ({ name, ...run }) => {
      const { widget } = await mounted()
      const { max, min, step, value } = slider(widget, name).props() as Record<string, number>
      expect({ max, min, step, value }).toEqual(run)
    }
  )

  it('reads a set plume as it stands on the plane, and one put out at no height and no breadth', async () => {
    const { widget } = await mounted()
    const lean = `Lateral lean${leaned(OPEN.lean_deg)}`
    expect(measured(widget)).toEqual([`Plume height${OPEN.height_m} m`, `Plume breadth${OPEN.breadth_m} m`, lean])
    await fired(widget)
    expect(measured(widget)).toEqual(['Plume height0 m', 'Plume breadth0 m', lean])
  })

  it.each(AIRS)('speaks each measure of the plume with “$unset” after it in $air', async ({ set, unset }) => {
    const { widget } = await mounted()
    await set(widget)
    expect(widget.findAll('.lookout-shaper [role=slider]').map(thumb => thumb.attributes('aria-valuetext'))).toEqual([
      `${OPEN.height_m} meters${unset}`,
      `${OPEN.breadth_m} meters${unset}`,
      `${OPEN.lean_deg} degrees${unset}`
    ])
  })
})

describe('a slider of the bench moved', () => {
  it('sets the fire by flying the flock again where a slider moves in clear air', async () => {
    const { asked, widget } = await watched()
    await fired(widget)
    slider(widget, 'Plume breadth').vm.$emit('change', 150)
    await flushPromises()
    const burnt = `/flight?drones=${DRONES.start}&fire=1`
    expect(asked).toEqual([burnt, `/flight?drones=${DRONES.start}`, burnt])
    expect([lit(widget), measured(widget)[1]]).toEqual([
      true,
      `Plume breadth${shaped({ ...PLUME, breadth: 1.5 }, WATCHED).breadth_m} m`
    ])
  })

  it('shapes the plume of a set fire with the flight left playing, the diamond moving with it', async () => {
    const { asked, widget } = await watched()
    slider(widget, 'Plume height').vm.$emit('change', 80)
    slider(widget, 'Lateral lean').vm.$emit('change', 40)
    await flushPromises()
    const { breadth_m, height_m, lean_deg } = shaped({ ...PLUME, across: 40 / 100, down: 1 - 80 / 100 }, WATCHED)
    expect(asked).toHaveLength(1)
    expect(measured(widget)).toEqual([
      `Plume height${height_m} m`,
      `Plume breadth${breadth_m} m`,
      `Lateral lean${leaned(lean_deg)}`
    ])
    expect(widget.get('.lookout-pin').text()).toBe(`${height_m} m · ${leaned(lean_deg, '+')}`)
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
  ])('draws a line to each flockmate $still, the flight standing at its opening', async ({ paused, reduced }) => {
    pause(paused)
    const { stand, widget } = await mounted(reduced)
    const neighbors = key(widget, 'Neighbors').element
    const shown = lined(stand, () => neighbors.click())
    await widget.vm.$nextTick()
    const hidden = lined(stand, () => neighbors.click())
    expect([timed(widget), shown - hidden]).toEqual([OPENING.toFixed(1), model.plan.neighbors])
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
    const order = widget.get('.lookout-dial[aria-label=Order]')
    expect(order.attributes('aria-label')).toBe('Order')
    expect(order.attributes('aria-valuetext')).toMatch(new RegExp(`^[01]\\.\\d\\d ${unit}$`, 'u'))
  })

  it('updates heat at rest as the height changes and clears all three heat readings when the fire goes out', async () => {
    const { widget } = await mounted(true)
    const heat = (): number => Number(widget.get('[aria-label=Heat] .lookout-dial-value').text())
    const initial = heat()
    expect(initial).toBeGreaterThan(0)
    expect(widget.get('[aria-label=Heated]').attributes('aria-valuenow')).not.toBe('0')
    expect(widget.get('[aria-label="Peak ΔT"]').attributes('aria-valuetext')).toMatch(/^\+[1-9]/u)
    slider(widget, 'Plume height').vm.$emit('change', 80)
    await widget.vm.$nextTick()
    expect(heat()).toBeGreaterThan(initial)
    await fired(widget)
    expect(heat()).toBe(0)
    expect(widget.get('[aria-label="Peak ΔT"]').attributes('aria-valuetext')).toBe('0 Kelvin')
    expect(widget.get('[aria-label=Heated]').attributes('aria-valuetext')).toBe('0%')
  })

  it('marks the clear order and reports coincident same-seed flights until Twin is switched off', async () => {
    const { widget } = await mounted()
    const order = widget.get('[aria-label=Order]')
    expect(order.text()).toContain(`Clr ${order.attributes('aria-valuetext')!.split(' ')[0]}`)
    expect(order.find('line[stroke="var(--th-series-2)"]').exists()).toBe(true)
    expect(widget.get('[aria-label=Apart]').attributes('aria-valuetext')).toBe('0.0 m')
    await key(widget, 'Twin').trigger('click')
    expect(widget.findAll('.lookout-dial > .lookout-label:last-child').map(under => under.text())).toEqual([
      '0–1.8k MW',
      '0–45 K',
      'Twin off'
    ])
    expect(order.find('line[stroke="var(--th-series-2)"]').exists()).toBe(false)
    expect(widget.findAll('.lookout-bow .lookout-value').at(-1)!.text()).toBe('Twin off')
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
