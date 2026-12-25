// @vitest-environment happy-dom
import { type VueWrapper, mount } from '@vue/test-utils'
import { describe, expect, it, vi } from 'vitest'

import { Flock } from '../../../docs/.vitepress/lib/front/flock.ts'
import { Roost3DPart } from '../../../docs/.vitepress/lib/roost/projection.ts'
import RoostView from '../../../docs/.vitepress/theme/roost.ts'
import sheet from '../../../docs/.vitepress/theme/styles/roost.css?raw'

import { type Browser, RELEASED, browser } from '../common/browser.ts'
import { computed, declared } from '../common/sheets.ts'

function mounted(reduced = false): { stand: Browser; view: VueWrapper } {
  const stand = browser(reduced)
  const view = mount(RoostView, { attachTo: document.body })
  stand.see(true)
  return { stand, view }
}

/**
 * Mounts the view over a flock held `height` meters up on a line, each drone
 * 16 m from the next, which drifts 1 m east at every step.
 */
async function flown(height: number): Promise<VueWrapper> {
  let drift = 0
  vi.spyOn(Flock.prototype, 'step').mockImplementation(function (this: Flock) {
    drift++
    this.positions.set(this.positions.map((_, at) => [16 * Math.floor(at / 3) + drift, 0, height][at % 3]!))
  })
  const { stand, view } = mounted()
  stand.frames.run(20, 50)
  await view.vm.$nextTick()
  return view
}

const chips = (view: VueWrapper): string[] => view.findAll('.kit-chip').map(chip => chip.text())

const presets = (view: VueWrapper): [string, string | undefined][] =>
  view.findAll('.kit-radios-item').map(item => [item.text(), item.attributes('data-state')])

describe('RoostView layout and telemetry', () => {
  it('renders the 3D stage, camera presets, altitude slice column, and three telemetry gauges', () => {
    const { view } = mounted()
    expect(view.get('[role=img]').attributes('aria-label')).toContain('circular roost')
    expect(view.find('.roost-drag-hint').text()).toBe('Drag to orbit')
    expect(presets(view)).toEqual([
      ['Orbit', 'checked'],
      ['Follow ringed', 'unchecked'],
      ['Horizon', 'unchecked'],
      ['Overhead', 'unchecked']
    ])
    expect(view.find('.roost-alt-head .roost-name').text()).toBe('Altitude slice')
    expect(view.findAll('.roost-alt-foot span').map(span => span.text())).toEqual([
      expect.stringMatching(/^Low \d+ m$/u),
      expect.stringMatching(/^High \d+ m$/u)
    ])
    expect(view.findAll('.roost-metric .roost-name').map(name => name.text())).toEqual([
      'Polarization',
      'Spacing',
      'Height'
    ])
  })

  it('switches camera presets and updates telemetry chips as frames run', async () => {
    const { stand, view } = mounted()
    stand.frames.run(12, 50)
    await view.vm.$nextTick()
    expect(chips(view)[0]).toMatch(/^Time\d+ s$/u)
    expect(chips(view)[1]).toMatch(/^Ringed\d+ m$/u)
    expect(view.findAll('.roost-metric-num').map(num => num.text())).toEqual([
      expect.stringMatching(/^\d\.\d{2}$/u),
      expect.stringMatching(/^\d+\.\d m$/u),
      expect.stringMatching(/^\d+ m$/u)
    ])

    const setMode = vi.spyOn(Roost3DPart.prototype, 'setMode')
    await view.get('input[value=horizon]').trigger('click')
    expect(setMode.mock.calls).toEqual([['horizon']])
    expect(presets(view).map(([, state]) => state)).toEqual(['unchecked', 'unchecked', 'checked', 'unchecked'])
  })
})

describe('RoostView altitude slice', () => {
  it.each([
    { height: 170, label: 145 },
    { height: 169, label: 161 },
    { height: 150, label: 161 },
    { height: 149, label: 145 }
  ])('sets the roost’s label at $label beside a flock $height m up', async ({ height, label }) => {
    const view = await flown(height)
    const slice = view.get('.roost-alt-svg')
    const level = 282 - (264 * height) / 300
    const y = (words: string): number =>
      Number(
        slice
          .findAll('text')
          .find(text => text.text() === words)!
          .attributes('y')
      )

    expect(Number(slice.get('circle').attributes('cy'))).toBeCloseTo(level)
    expect(y('RINGED')).toBeCloseTo(level + 3)
    expect(y('ROOST')).toBeCloseTo(label)
    expect(
      [
        ...slice
          .get('path')
          .attributes('d')!
          .matchAll(/h([\d.]+)V/gu)
      ].map(([, width]) => Number(width))
    ).toEqual(
      Object.assign(
        Array.from({ length: 30 }, () => 0),
        { [Math.floor(height / 10)]: 74 }
      )
    )
  })
})

describe('RoostView gauges', () => {
  it('says what each band marks and draws the fill above it', () => {
    const { view } = mounted()
    const banded = view.findAll('.roost-metric').filter(metric => metric.find('.roost-gauge-band').exists())
    expect(banded.map(metric => metric.get('.roost-metric-sub').text())).toEqual([
      expect.stringContaining('The band is an outdoor drone flock’s 12–30 m.'),
      expect.stringContaining('The band runs from the lowest drone to the highest.')
    ])
    const gauge = banded[1]!.get('.roost-gauge')
    expect([...gauge.element.children].map(part => part.className)).toEqual([
      'roost-gauge-band',
      'roost-gauge-fill',
      'roost-gauge-tick'
    ])
    expect(computed(gauge.html(), 'position', '.roost-gauge-fill', sheet)).toBe('relative')
  })

  it('fills each gauge to its reading’s share of the scale', async () => {
    const view = await flown(150)
    expect(view.findAll('.roost-gauge-fill').map(fill => (fill.element as HTMLElement).style.width)).toEqual([
      '100%',
      '50%',
      '50%'
    ])
  })

  it('packs each gauge’s rows at the top of its card, so the three sit level', () => {
    expect(declared('align-content', '.roost-metric', sheet)).toBe('start')
  })
})

describe('RoostView interactions and teardown', () => {
  it('drags to orbit on pointer capture and ignores clicks on camera buttons or uncaptured moves', () => {
    const { view } = mounted(true)
    const card = view.get('.roost-stage-card').element as HTMLElement
    const captured = new Set<number>()
    card.setPointerCapture = vi.fn<(id: number) => void>(id => {
      captured.add(id)
    })
    card.hasPointerCapture = vi.fn<(id: number) => boolean>(id => captured.has(id))
    const drag = vi.spyOn(Roost3DPart.prototype, 'drag')

    const camButton = view.findAll('.kit-radios-item')[1]!.element as HTMLElement
    camButton.dispatchEvent(
      Object.assign(new Event('pointerdown', { bubbles: true }), { clientX: 10, clientY: 10, pointerId: 1 })
    )
    expect(card.setPointerCapture).not.toHaveBeenCalled()

    card.dispatchEvent(
      Object.assign(new Event('pointermove', { bubbles: true }), { clientX: 20, clientY: 20, pointerId: 1 })
    )
    expect(card.hasPointerCapture).toHaveBeenCalledWith(1)

    card.dispatchEvent(
      Object.assign(new Event('pointerdown', { bubbles: true }), { clientX: 100, clientY: 100, pointerId: 2 })
    )
    expect(card.setPointerCapture).toHaveBeenCalledWith(2)
    card.dispatchEvent(
      Object.assign(new Event('pointermove', { bubbles: true }), { clientX: 140, clientY: 120, pointerId: 2 })
    )
    card.dispatchEvent(
      Object.assign(new Event('pointermove', { bubbles: true }), { clientX: 150, clientY: 130, pointerId: 2 })
    )
    expect(drag.mock.calls).toEqual([
      [expect.closeTo(-0.32), expect.closeTo(0.12)],
      [expect.closeTo(-0.08), expect.closeTo(0.06)]
    ])
  })

  it('leaves a vertical swipe on the stage to scroll the page', () => {
    expect(declared('touch-action', '.roost-stage', sheet)).toBe('pan-y')
  })

  it('leaves no listener, observer, animation frame, or canvas behind once it unmounts', () => {
    const { stand, view } = mounted()
    stand.frames.run(3)
    expect(stand.held().canvases).toBe(1)
    view.unmount()
    expect(stand.held()).toEqual(RELEASED)
  })
})
