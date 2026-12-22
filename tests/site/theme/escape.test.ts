// @vitest-environment happy-dom
import { type VueWrapper, mount } from '@vue/test-utils'
import { wcagContrast } from 'culori'
import { afterEach, describe, expect, it } from 'vitest'

import { frameAt, peakShare, peakTime, pulseProfile } from '../../../docs/.vitepress/lib/escape/data.ts'
import { HEAT_K } from '../../../docs/.vitepress/lib/escape/drawing.ts'
import * as sweep from '../../../docs/.vitepress/lib/escape/sweep.ts'
import escapeCss from '../../../docs/.vitepress/theme/styles/escape.css?raw'
import ResultsEscape from '../../../docs/.vitepress/theme/escape.ts'
import { type Browser, RELEASED, browser } from '../common/browser.ts'
import { FLOORS } from '../common/contrast.ts'

/**
 * The slowest approach speed at which any drone is alarmed or firing, which the
 * view opens on.
 */
const OPENING = sweep.SPEEDS.find(speed => pulseProfile(speed).some(sample => sample.v > 0))!

/**
 * A mounted escape cross-section beside its stand-in browser.
 */
interface Mounted {
  stand: Browser
  widget: VueWrapper
}

/**
 * Mounts the escape elevation component into the document, running or still
 * under reduced motion.
 */
function mounted(reduced = false): Mounted {
  const stand = browser(reduced)
  const widget = mount(ResultsEscape, { attachTo: document.body })
  stand.see(true)
  return { stand, widget }
}

afterEach(() => {
  delete document.documentElement.dataset.paused
  document.documentElement.classList.remove('dark')
})

describe('the escape elevation layout', () => {
  it('renders the header, a pill per flown speed, canvas, KEY button, slider, and three sparkline columns', () => {
    const { widget } = mounted(true)
    expect(widget.get('.escape-title').text()).toBe('FIRE ESCAPE · ELEVATION')
    expect(widget.findAll('.escape-pill').map(pill => pill.text())).toEqual(sweep.SPEEDS.map(speed => `${speed} M/S`))
    expect(widget.get('.escape-pill[aria-pressed="true"]').text()).toBe(`${OPENING} M/S`)
    expect(widget.get('canvas.escape-canvas').attributes('aria-label')).not.toMatch(/soar/iu)
    expect(widget.get('.escape-key-btn').text()).toContain('KEY')
    expect(widget.get('[role="slider"]').attributes()).toMatchObject({
      'aria-label': 'Scrub flight time',
      'aria-valuemax': String(sweep.DURATION_S),
      'aria-valuemin': '0'
    })
    expect(widget.findAll('.escape-pulse-ticks span').map(tick => tick.text())).toEqual(
      Array.from({ length: 7 }, (_, tick) => `${Math.round((tick * sweep.DURATION_S) / 6)}S`)
    )
    expect(widget.findAll('.escape-col .escape-caps').map(el => el.text())).toEqual([
      'EXCESS HEAT',
      'END RADIUS',
      'POLARIZATION'
    ])
  })

  it('opens on the slowest speed that raises an alarm, at its peak', () => {
    const { widget } = mounted(true)
    expect(widget.get('[role="slider"]').attributes('aria-valuenow')).toBe(String(peakTime(OPENING)))
  })

  it.each([
    { key: 'Home', side: 'AHEAD', time: 0 },
    { key: 'End', side: 'BEHIND', time: sweep.DURATION_S }
  ])('places the flock’s center $side of the fastest front at $key', async ({ key, side, time }) => {
    const { widget } = mounted(true)
    await widget.findAll('.escape-pill').at(-1)!.trigger('click')
    await widget.get('[role="slider"]').trigger('keydown', { key })
    const { aheadM } = frameAt(sweep.SPEEDS.at(-1)!, time)
    expect(widget.get('.escape-clear-tag').text()).toBe(`CENTER ${Math.abs(aheadM)}M ${side}`)
  })
})

describe('the escape drawing', () => {
  it('names each heat edge below the badges laid over the top of the sky', async () => {
    const { stand, widget } = mounted(true)
    stand.resize(340, 262)
    stand.context.fillText!.mockClear()
    await widget.get('[role="slider"]').trigger('keydown', { key: 'Home' })

    const baselines = stand.context
      .fillText!.mock.calls.filter(([text]) => /^\+\d+K$/u.test(text as string))
      .map(([, , y]) => y as number)
    expect(baselines).toHaveLength(HEAT_K.length)
    // The badges reach 36 px down the sky, and the 9 px lettering rises above its baseline.
    expect(Math.min(...baselines) - 9).toBeGreaterThan(36)
  })
})

describe('the escape readings', () => {
  it('moves to the peak and the readings of the chosen approach speed', async () => {
    const { widget } = mounted(true)
    const spec = sweep.SWEEP.at(-1)!
    const button = widget.findAll('.escape-pill').at(-1)!
    await button.trigger('click')
    expect(button.attributes('aria-pressed')).toBe('true')
    expect(widget.get('[role="slider"]').attributes('aria-valuenow')).toBe(String(peakTime(spec.speed_m_s)))
    expect(widget.get('.escape-pulse-head').text()).toContain(
      `FIRST PULSE ${sweep.printed(spec.front_speed_m_s.mean, 1)} M/S · ` +
        `${sweep.printed(spec.firing_pulses.mean, 1)} PULSES`
    )
    expect(widget.findAll('.escape-big')[0]!.text()).toBe(sweep.metricsFor(spec)[0]!.fire)
  })

  it('draws the pulse band against the largest share of any speed', () => {
    const { widget } = mounted(true)
    const line = widget.findAll('.escape-pulse-svg path')[1]!.attributes('d')!
    const heights = [...line.matchAll(/,([\d.]+)/gu)].map(match => Number(match[1]))
    const speed = OPENING
    const peak = frameAt(speed, peakTime(speed))
    const share = (peak.alarmed + peak.firing) / sweep.DRONE_COUNT
    expect(Math.min(...heights)).toBeCloseTo(31 - (share / peakShare()) * 27, 1)
  })

  it('reads the share of the flock alarmed or firing under the pointer', async () => {
    const { widget } = mounted(true)
    const slider = widget.get('[role="slider"]')
    slider.element.getBoundingClientRect = () => new DOMRect(0, 0, 400, 34)
    await slider.trigger('mousemove', { clientX: 100 })
    const frame = frameAt(OPENING, sweep.DURATION_S / 4)
    expect(widget.get('.escape-pulse-tip').text()).toBe(
      `T ${(sweep.DURATION_S / 4).toFixed(1)}S · ${frame.alarmed + frame.firing} ACTIVE`
    )
    await slider.trigger('mouseleave')
    expect(widget.find('.escape-pulse-tip').exists()).toBe(false)
    await slider.trigger('click', { clientX: 100 })
    expect(slider.attributes('aria-valuenow')).toBe(String(sweep.DURATION_S / 4))
  })

  it('reveals the comparison tooltip on sparkline column activation', async () => {
    const { widget } = mounted(true)
    const firstCol = widget.findAll('.escape-col')[0]!
    expect(firstCol.find('[role="tooltip"]').exists()).toBe(false)
    await firstCol.trigger('click')
    expect(firstCol.get('[role="tooltip"]').text()).toContain('SOLID FIRE')
    expect(firstCol.get('[role="tooltip"]').text()).toContain('DASHED CTRL')
  })
})

describe('the escape KEY popover', () => {
  it('opens the KEY popover with readings out of the whole flock, isolates layers, and resets on Escape', async () => {
    const { widget } = mounted(true)
    const keyBtn = widget.get('.escape-key-btn')
    expect(keyBtn.attributes('aria-expanded')).toBe('false')
    expect(widget.find('#escape-key-popover').exists()).toBe(false)

    await keyBtn.trigger('click')
    expect(keyBtn.attributes('aria-expanded')).toBe('true')
    const rows = widget.findAll('.escape-key-row')
    const speed = OPENING
    const frame = frameAt(speed, peakTime(speed))
    expect(rows.map(row => [row.get('.escape-key-name').text(), row.get('.escape-key-val').text()])).toEqual([
      ['FIRING', `${frame.firing}/${sweep.DRONE_COUNT}`],
      ['ALARMED', `${frame.alarmed}/${sweep.DRONE_COUNT}`],
      ['THERMAL CTRL', `${frame.ctrlRadiusM}M`],
      ['HEAT', '+2/6/12K']
    ])

    await rows[3]!.trigger('click')
    expect(rows[3]!.attributes('data-active')).toBe('true')

    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' }))
    await widget.vm.$nextTick()
    expect(widget.find('#escape-key-popover').exists()).toBe(false)
    expect(keyBtn.attributes('aria-expanded')).toBe('false')
  })
})

describe('the escape scrubbing and lifecycle', () => {
  it('scrubs by about 2 s and 10 s with the arrows and to either end with Home and End', async () => {
    const { widget } = mounted(true)
    const slider = widget.get('[role="slider"]')
    const now = () => Number(slider.attributes('aria-valuenow'))

    await slider.trigger('keydown', { key: 'Home' })
    expect(now()).toBe(0)

    await slider.trigger('keydown', { key: 'ArrowRight' })
    expect(now()).toBe(2)
    expect(widget.get('.escape-btn').text()).toBe('PLAY')

    await slider.trigger('keydown', { key: 'ArrowRight', shiftKey: true })
    expect(now()).toBe(12)

    await slider.trigger('keydown', { key: 'ArrowLeft' })
    expect(now()).toBe(10)

    await slider.trigger('keydown', { key: 'End' })
    expect(now()).toBe(sweep.DURATION_S)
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
