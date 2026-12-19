// @vitest-environment happy-dom
import { type VueWrapper, enableAutoUnmount, mount } from '@vue/test-utils'
import { wcagContrast }                              from 'culori'
import { afterEach, describe, expect, it }           from 'vitest'

import escapeCss                           from '../../../docs/.vitepress/theme/styles/escape.css?raw'
import ResultsEscape                       from '../../../docs/.vitepress/theme/escape.ts'
import { type Browser, RELEASED, browser } from '../common/browser.ts'
import { FLOORS }                          from '../common/contrast.ts'

/**
 * A mounted escape cross-section beside its stand-in browser.
 */
interface Mounted {
  stand  : Browser
  widget : VueWrapper
}

/**
 * Mounts the escape elevation component into the document, running or still
 * under reduced motion.
 */
function mounted(reduced = false): Mounted {
  const stand  = browser(reduced)
  const widget = mount(ResultsEscape, { attachTo: document.body })
  stand.see(true)
  return { stand, widget }
}

enableAutoUnmount(afterEach)

afterEach(() => {
  delete document.documentElement.dataset.paused
  document.documentElement.classList.remove('dark')
})

describe('the escape elevation layout', () => {
  it('renders the uppercase mono header, five speed pills, canvas, KEY button, slider, and three sparkline columns', () => {
    const { widget } = mounted(true)
    expect(widget.get('.escape-title').text()).toBe('FIRE ESCAPE · ELEVATION')
    expect(widget.findAll('.escape-pill').map(pill => pill.text())).toEqual(['0.5 M/S', '1 M/S', '2 M/S', '4 M/S', '8 M/S'])
    expect(widget.get('.escape-pill[aria-pressed="true"]').text()).toBe('1 M/S')
    expect(widget.find('canvas.escape-canvas').exists()).toBe(true)
    expect(widget.get('.escape-clear-tag').text()).toMatch(/M CLEAR$/u)
    expect(widget.get('.escape-key-btn').text()).toContain('KEY')
    expect(widget.get('[role="slider"]').attributes()).toMatchObject({
      'aria-label'    : 'Scrub firing wave time',
      'aria-valuemax' : '26',
      'aria-valuemin' : '0'
    })
    expect(widget.findAll('.escape-col .escape-caps').map(el => el.text())).toEqual([
      'EXCESS HEAT',
      'END RADIUS',
      'POLARIZATION'
    ])
  })

  it('updates metrics and wave readings when switching approach speeds', async () => {
    const { widget } = mounted(true)
    const buttons    = widget.findAll('.escape-pill')
    await buttons[4]!.trigger('click')
    expect(buttons[4]!.attributes('aria-pressed')).toBe('true')
    expect(widget.find('.escape-pulse-head').text()).toContain('21.9 M/S')
    expect(widget.findAll('.escape-big')[0]!.text()).toBe('+7.4 K')
  })

  it('reveals the comparison tooltip on sparkline column activation', async () => {
    const { widget } = mounted(true)
    const firstCol   = widget.findAll('.escape-col')[0]!
    expect(firstCol.find('[role="tooltip"]').exists()).toBe(false)
    await firstCol.trigger('click')
    expect(firstCol.get('[role="tooltip"]').text()).toContain('SOLID FIRE')
    expect(firstCol.get('[role="tooltip"]').text()).toContain('DASHED CTRL')
  })
})

describe('the escape KEY popover', () => {
  it('opens the KEY popover, isolates layers, and resets on Escape', async () => {
    const { widget } = mounted(true)
    const keyBtn     = widget.get('.escape-key-btn')
    expect(keyBtn.attributes('aria-expanded')).toBe('false')
    expect(widget.find('#escape-key-popover').exists()).toBe(false)

    await keyBtn.trigger('click')
    expect(keyBtn.attributes('aria-expanded')).toBe('true')
    const rows = widget.findAll('.escape-key-row')
    expect(rows.map(row => row.get('.escape-key-name').text())).toEqual([
      'FIRE WAVE',
      'REST · ALERT',
      'THERMAL CTRL',
      'UPDRAFT'
    ])

    await rows[2]!.trigger('click')
    expect(rows[2]!.attributes('data-active')).toBe('true')

    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' }))
    await widget.vm.$nextTick()
    expect(widget.find('#escape-key-popover').exists()).toBe(false)
    expect(keyBtn.attributes('aria-expanded')).toBe('false')
  })
})

describe('the escape scrubbing and lifecycle', () => {
  it('scrubs the wave-pulse seismograph with keyboard arrows, Home, and End', async () => {
    const { widget } = mounted(true)
    const slider     = widget.get('[role="slider"]')
    const initial    = Number(slider.attributes('aria-valuenow'))

    await slider.trigger('keydown', { key: 'ArrowRight' })
    expect(Number(slider.attributes('aria-valuenow'))).toBeGreaterThan(initial)
    expect(widget.get('.escape-btn').text()).toBe('PLAY')

    await slider.trigger('keydown', { key: 'Home' })
    expect(slider.attributes('aria-valuenow')).toBe('0')

    await slider.trigger('keydown', { key: 'End' })
    expect(slider.attributes('aria-valuenow')).toBe('26')
  })

  it('repaints in dark mode and releases every frame, listener, and observer on unmount', () => {
    const { stand, widget } = mounted()
    stand.frames.run(3)
    expect(stand.held().canvases).toBe(1)

    document.documentElement.classList.add('dark')
    stand.mutate('class')
    expect(stand.wrote('fillStyle')).toContain('#141418')

    widget.unmount()
    expect(stand.held()).toEqual(RELEASED)
  })
})

describe('the escape accessibility and contrast', () => {
  it('holds animation still under prefers-reduced-motion and clears CSS transitions', () => {
    const { stand } = mounted(true)
    expect(stand.held().frames).toBe(0)
    expect(escapeCss).toContain('@media (prefers-reduced-motion: reduce)')
  })

  it('meets WCAG AA text and mark contrast in both light and dark schemes', () => {
    for (const ink of ['#116d4c', '#324c8c', '#8a4b00', '#5b5b5e', '#17171b']) {
      expect(wcagContrast('#f8f7f5', ink)).toBeGreaterThanOrEqual(FLOORS.text)
    }
    for (const mark of ['#1e9167', '#5069ad', '#995500']) {
      expect(wcagContrast('#f8f7f5', mark)).toBeGreaterThanOrEqual(FLOORS.mark)
    }
    for (const ink of ['#52bc91', '#8aa5e6', '#d49454', '#a6a5a4', '#f2f1ee']) {
      expect(wcagContrast('#141418', ink)).toBeGreaterThanOrEqual(FLOORS.text)
    }
    for (const mark of ['#43a67d', '#657ec1', '#c38243']) {
      expect(wcagContrast('#141418', mark)).toBeGreaterThanOrEqual(FLOORS.mark)
    }
  })
})
