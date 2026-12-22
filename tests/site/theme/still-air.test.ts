// @vitest-environment happy-dom
import { type DOMWrapper, type VueWrapper, mount } from '@vue/test-utils'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import * as stillAir from '../../../docs/.vitepress/lib/results/still-air.ts'
import ResultsScaling from '../../../docs/.vitepress/theme/still-air.ts'

const SWEPT = '../../../docs/.vitepress/lib/measured/still-air.json'

let resizeCallback: ResizeObserverCallback | null = null
let rafQueue: FrameRequestCallback[] = []
let reducedMotion = false

class MockResizeObserver {
  public constructor(callback: ResizeObserverCallback) {
    resizeCallback = callback
  }

  public disconnect = vi.fn<() => void>()

  public observe = vi.fn<() => void>()

  public unobserve = vi.fn<() => void>()
}

const flushRaf = (steps = 60): void => {
  let time = 16
  for (let step = 0; step < steps && rafQueue.length > 0; step += 1) {
    rafQueue.shift()!(time)
    time += 16
  }
}

const box = (element: Element, height: number, top: number): void => {
  vi.spyOn(element, 'getBoundingClientRect').mockReturnValue({
    bottom: top + height,
    height,
    left: 0,
    right: 688,
    toJSON: () => ({}),
    top,
    width: 688,
    x: 0,
    y: top
  })
}

const resize = async (wrapper: VueWrapper, column: number, host: number): Promise<void> => {
  Object.defineProperty(wrapper.element, 'clientWidth', { configurable: true, value: column })
  Object.defineProperty(wrapper.find('.sb-svg-host').element, 'clientWidth', { configurable: true, value: host })
  resizeCallback?.([], {} as ResizeObserver)
  await wrapper.vm.$nextTick()
}

const narrow = (wrapper: VueWrapper): Promise<void> => resize(wrapper, 390, 360)

const dockName = (wrapper: VueWrapper): string => wrapper.find('.sb-dock-name').text()

const nodeAt = (wrapper: VueWrapper): { x: number; y: number } => {
  const node: DOMWrapper<Element> = wrapper.find('.sb-svg circle.sb-node')
  return { x: Number(node.attributes('cx')), y: Number(node.attributes('cy')) }
}

beforeEach(() => {
  resizeCallback = null
  rafQueue = []
  reducedMotion = false
  vi.stubGlobal('ResizeObserver', MockResizeObserver)
  vi.stubGlobal(
    'matchMedia',
    vi.fn<(query: string) => MediaQueryList>(() => ({
      addEventListener: vi.fn<() => void>(),
      addListener: vi.fn<() => void>(),
      dispatchEvent: vi.fn<() => boolean>(),
      matches: reducedMotion,
      media: '(prefers-reduced-motion: reduce)',
      onchange: null,
      removeEventListener: vi.fn<() => void>(),
      removeListener: vi.fn<() => void>()
    }))
  )
  vi.stubGlobal(
    'requestAnimationFrame',
    vi.fn<(cb: FrameRequestCallback) => number>(cb => {
      rafQueue.push(cb)
      return rafQueue.length
    })
  )
  vi.stubGlobal('cancelAnimationFrame', vi.fn<(id: number) => void>())
})

afterEach(() => {
  delete document.documentElement.dataset.paused
  document.body.innerHTML = ''
  vi.unstubAllGlobals()
})

describe('ResultsScaling desktop stage and pillars', () => {
  it('renders the seven titled pillar tabs, desktop SVG stage, six dock cards, and two companion charts', () => {
    const wrapper = mount(ResultsScaling, { attachTo: document.body })

    expect(wrapper.findAll('[role="tab"]')).toHaveLength(7)
    expect(wrapper.find('.sb-stage svg').exists()).toBe(true)
    expect(wrapper.findAll('.sb-dock-btn')).toHaveLength(6)
    expect(wrapper.findAll('.sb-mini')).toHaveLength(2)
    expect(dockName(wrapper)).toBe(stillAir.STATISTICS[2]!.name)
  })

  it('switches the active pillar on click, hover, focus, and arrow, Home, and End keys', async () => {
    const wrapper = mount(ResultsScaling, { attachTo: document.body })
    const tabs = wrapper.findAll('[role="tab"]')
    const picked = async (tab: number, event: string, key?: string): Promise<string> => {
      await tabs[tab]!.trigger(event, { key })
      return dockName(wrapper)
    }

    expect(await picked(0, 'click')).toBe(stillAir.STATISTICS[0]!.name)
    expect(await picked(0, 'keydown', 'ArrowRight')).toBe(stillAir.STATISTICS[1]!.name)
    expect(document.activeElement).toBe(tabs[1]!.element)
    expect(await picked(1, 'keydown', 'ArrowLeft')).toBe(stillAir.STATISTICS[0]!.name)
    expect(await picked(0, 'keydown', 'End')).toBe(stillAir.STATISTICS[6]!.name)
    expect(await picked(6, 'keydown', 'Home')).toBe(stillAir.STATISTICS[0]!.name)
    expect(await picked(0, 'keydown', 'Enter')).toBe(stillAir.STATISTICS[0]!.name)
    expect(await picked(4, 'mouseenter')).toBe(stillAir.STATISTICS[4]!.name)
    expect(await picked(3, 'focus')).toBe(stillAir.STATISTICS[3]!.name)
    expect(wrapper.find('[role="tabpanel"]').attributes('id')).toBe(tabs[3]!.attributes('aria-controls'))
  })

  it('names the system of a norm measured on something other than starlings', () => {
    const wrapper = mount(ResultsScaling, { attachTo: document.body })
    const spacing = stillAir.STATISTICS.find(stat => stat.key === 'spacing_m')!

    expect(spacing.system).not.toBe('starlings')
    expect(wrapper.find('.sb-sub').text()).toContain(
      `The norm for ${spacing.name.toLowerCase()} was measured on ${spacing.system}.`
    )
  })
})

describe('ResultsScaling dock, companion charts, and fixed-speed overlay', () => {
  it('draws the fixed-speed control, marking each mean past the axis with a titled triangle', async () => {
    const wrapper = mount(ResultsScaling, { attachTo: document.body })
    const toggle = wrapper.find('.sb-fixed')
    expect(toggle.attributes('aria-pressed')).toBe('false')
    expect(wrapper.findAll('.sb-offscale')).toHaveLength(0)

    await toggle.trigger('click')

    expect(toggle.attributes('aria-pressed')).toBe('true')
    expect(wrapper.findAll('path[stroke-dasharray="5 4"]')).toHaveLength(6)
    expect(wrapper.findAll('.sb-offscale title').map(title => title.text())).toEqual([
      'Fixed-speed 0.09×, past the axis',
      'Fixed-speed 29.02×, past the axis',
      'Fixed-speed 0.09×, past the axis'
    ])
  })

  it('pins and resets a flock size from the dock and a companion chart', async () => {
    const wrapper = mount(ResultsScaling, { attachTo: document.body })
    const reset = wrapper.find('.sb-reset')
    const dockBtns = wrapper.findAll('.sb-dock-btn')
    const pressed = (size: number): string | undefined => dockBtns[size]!.attributes('aria-pressed')
    expect(reset.attributes('disabled')).toBeDefined()

    await dockBtns[2]!.trigger('mouseenter')
    expect(dockBtns[2]!.attributes('data-active')).toBe('true')
    await dockBtns[2]!.trigger('mouseleave')
    await dockBtns[2]!.trigger('focus')
    expect(dockBtns[2]!.attributes('data-active')).toBe('true')
    await dockBtns[2]!.trigger('blur')
    expect(dockBtns[2]!.attributes('data-active')).toBe('false')

    await dockBtns[4]!.trigger('click')
    expect(pressed(4)).toBe('true')
    expect(reset.attributes('disabled')).toBeUndefined()
    await reset.trigger('click')
    expect(pressed(4)).toBe('false')

    const hit = wrapper.findAll('.sb-mini-hit')[1]!
    await hit.trigger('mouseenter')
    expect(wrapper.find('.sb-mini-value').text()).toMatch(/m\/s$/u)
    await hit.trigger('click')
    expect(pressed(1)).toBe('true')
    await hit.trigger('click')
    expect(pressed(1)).toBe('false')
    await hit.trigger('mouseleave')
    expect(wrapper.find('.sb-mini-value').exists()).toBe(false)
  })
})

describe('ResultsScaling over an unmeasured statistic', () => {
  it('leaves an unmeasured mean off the ribbon and reads it as a dash', async () => {
    const swept = structuredClone((await import(SWEPT, { with: { type: 'json' } })).default)
    swept.statistics.wave_speed_m_s.flocking[0].mean = null
    swept.statistics.wave_speed_m_s.flocking[0].error = null
    vi.resetModules()
    vi.doMock(SWEPT, () => ({ default: swept }))
    const { default: Unmeasured } = await import('../../../docs/.vitepress/theme/still-air.ts')

    const wrapper = mount(Unmeasured, { attachTo: document.body })
    const card = wrapper.find('.sb-dock-btn')

    expect(wrapper.findAll('.sb-svg circle.sb-node')).toHaveLength(41)
    expect(card.find('.sb-db-ratio').text()).toBe('—')
    expect(card.find('.sb-db-bar-fill').attributes('style')).toContain('0.0%')
    vi.doUnmock(SWEPT)
    vi.resetModules()
  })
})

describe('ResultsScaling magnetic reticle', () => {
  it('captures the nearest ribbon on pointermove and pins it on click', async () => {
    const wrapper = mount(ResultsScaling, { attachTo: document.body })
    const svg = wrapper.find('.sb-stage svg')
    box(svg.element, 336, 0)

    await svg.trigger('pointermove', { clientX: 62, clientY: 168 })
    expect(wrapper.find('.sb-reticle').exists()).toBe(true)
    await svg.trigger('click', { clientX: 62, clientY: 168 })
    expect(wrapper.find('.sb-reset').attributes('disabled')).toBeUndefined()

    await svg.trigger('pointermove', { clientX: 62, clientY: 5 })
    expect(wrapper.find('.sb-reticle').exists()).toBe(false)
    await svg.trigger('pointerleave')
  })

  it('captures and pins a ribbon on the narrow stage', async () => {
    const wrapper = mount(ResultsScaling, { attachTo: document.body })
    await narrow(wrapper)
    const svg = wrapper.find('.sb-mobile-stage svg')
    box(svg.element, 442, 0)
    const node = svg.find('circle.sb-node')

    const over = { clientX: (Number(node.attributes('cx')) / 360) * 688, clientY: Number(node.attributes('cy')) }

    await svg.trigger('pointermove', over)
    expect(wrapper.find('.sb-reticle').exists()).toBe(true)
    await svg.trigger('click', over)
    expect(wrapper.find('.sb-reset').attributes('disabled')).toBeUndefined()
  })
})

describe('ResultsScaling narrow stage', () => {
  it.each([
    { column: 624, upright: false },
    { column: 620, upright: false },
    { column: 619, upright: true }
  ])('turns vertical by its own width, not its canvas’s: $column px', async ({ column, upright }) => {
    const wrapper = mount(ResultsScaling, { attachTo: document.body })

    await resize(wrapper, column, column - 30)

    expect(wrapper.find('.sb-mobile-stage').exists()).toBe(upright)
    expect(wrapper.find('.sb-stage').exists()).toBe(!upright)
    wrapper.unmount()
  })

  it('steps its tabs down the column once vertical', async () => {
    const wrapper = mount(ResultsScaling, { attachTo: document.body })
    await narrow(wrapper)
    const tabs = wrapper.findAll('.sb-m-tab')

    expect(wrapper.find('.sb-stage').exists()).toBe(false)
    expect(wrapper.find('[role="tablist"]').attributes('aria-orientation')).toBe('vertical')
    await tabs[5]!.trigger('click')
    await tabs[5]!.trigger('focus')
    await tabs[5]!.trigger('keydown', { key: 'ArrowDown' })
    expect(dockName(wrapper)).toBe(stillAir.STATISTICS[6]!.name)
    await tabs[6]!.trigger('keydown', { key: 'ArrowUp' })
    expect(dockName(wrapper)).toBe(stillAir.STATISTICS[5]!.name)
    wrapper.unmount()
  })
})

describe('ResultsScaling while motion is held', () => {
  it.each([
    { moves: true, paused: 'false' },
    { moves: false, paused: 'true' }
  ])('shifts marks across the axes on scroll only while data-paused is not true: $paused', async row => {
    document.documentElement.dataset.paused = row.paused
    const wrapper = mount(ResultsScaling, { attachTo: document.body })
    box(wrapper.element, 300, 100)
    const still = nodeAt(wrapper)

    window.dispatchEvent(new Event('scroll'))
    await wrapper.vm.$nextTick()

    expect(nodeAt(wrapper).x !== still.x).toBe(row.moves)
    expect(nodeAt(wrapper).y).toBe(still.y)
    wrapper.unmount()
  })

  it.each([
    { paused: 'false', reduced: false, resting: false },
    { paused: 'true', reduced: false, resting: true },
    { paused: 'false', reduced: true, resting: true }
  ])('jumps the spotlight only while motion is held: paused $paused, reduced $reduced', async row => {
    document.documentElement.dataset.paused = row.paused
    reducedMotion = row.reduced
    const wrapper = mount(ResultsScaling, { attachTo: document.body })
    const spotlight = (): string => wrapper.find('.sb-spotlight').attributes('x')!
    const before = spotlight()

    await wrapper.findAll('[role="tab"]')[6]!.trigger('click')
    expect(spotlight() !== before).toBe(row.resting)

    flushRaf()
    await wrapper.vm.$nextTick()
    expect(spotlight()).not.toBe(before)
    wrapper.unmount()
  })
})
