// @vitest-environment happy-dom
import { type VueWrapper, mount } from '@vue/test-utils'
import { describe, expect, it, vi } from 'vitest'

import RoostView from '../../../docs/.vitepress/theme/roost.ts'
import sheet from '../../../docs/.vitepress/theme/styles/roost.css?raw'

import { type Browser, RELEASED, browser } from '../common/browser.ts'
import { computed } from '../common/sheets.ts'

function mounted(reduced = false): { stand: Browser; view: VueWrapper } {
  const stand = browser(reduced)
  const view = mount(RoostView, { attachTo: document.body })
  stand.see(true)
  return { stand, view }
}

const chips = (view: VueWrapper): string[] => view.findAll('.kit-chip').map(chip => chip.text())

describe('RoostView layout and telemetry', () => {
  it('renders the 3D stage, camera presets, altitude slice column, and three telemetry gauges', () => {
    const { view } = mounted()
    expect(view.get('[role=img]').attributes('aria-label')).toContain('circular roost')
    expect(view.find('.roost-drag-hint').text()).toBe('Drag to orbit')
    expect(view.findAll('[role=radio]').map(button => [button.text(), button.attributes('aria-checked')])).toEqual([
      ['Orbit', 'true'],
      ['Follow ringed', 'false'],
      ['Horizon', 'false'],
      ['Overhead', 'false']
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

    const buttons = view.findAll('[role=radio]')
    await buttons[2]!.trigger('click')
    expect(buttons[2]!.attributes('aria-checked')).toBe('true')
    expect(buttons[0]!.attributes('aria-checked')).toBe('false')
  })
})

describe('RoostView gauges', () => {
  it('says what each band marks and draws the fill above it', () => {
    const { view } = mounted()
    const banded = view.findAll('.roost-metric').filter(metric => metric.find('.roost-gauge-band').exists())
    expect(banded.map(metric => metric.get('.roost-metric-sub').text())).toEqual([
      expect.stringContaining('The band marks 12–30 m.'),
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

    const camButton = view.findAll('[role=radio]')[1]!.element as HTMLElement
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
    expect(card.hasPointerCapture).toHaveBeenCalledWith(2)
  })

  it('leaves no listener, observer, animation frame, or canvas behind once it unmounts', () => {
    const { stand, view } = mounted()
    stand.frames.run(3)
    expect(stand.held().canvases).toBe(1)
    view.unmount()
    expect(stand.held()).toEqual(RELEASED)
  })
})
