// @vitest-environment happy-dom
import { mount }                                           from '@vue/test-utils'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { STATISTICS } from '../../../docs/.vitepress/lib/results/still-air.ts'
import ResultsScaling from '../../../docs/.vitepress/theme/still-air.ts'

let resizeCallback: ResizeObserverCallback | null = null
let rafQueue: FrameRequestCallback[]              = []
let reducedMotion                                 = false

class MockResizeObserver {
  public constructor(callback: ResizeObserverCallback) {
    resizeCallback = callback
  }

  public disconnect = vi.fn<() => void>()

  public observe = vi.fn<() => void>()

  public unobserve = vi.fn<() => void>()
}

const flushRaf = (steps = 40): void => {
  let time = 16
  for (let step = 0; step < steps && rafQueue.length > 0; step += 1) {
    rafQueue.shift()!(time)
    time += 16
  }
}

beforeEach(() => {
  resizeCallback = null
  rafQueue       = []
  reducedMotion  = false
  vi.stubGlobal('ResizeObserver', MockResizeObserver)
  vi.stubGlobal('matchMedia', vi.fn<(query: string) => MediaQueryList>(() => ({
    addEventListener    : vi.fn<() => void>(),
    addListener         : vi.fn<() => void>(),
    dispatchEvent       : vi.fn<() => boolean>(),
    matches             : reducedMotion,
    media               : '(prefers-reduced-motion: reduce)',
    onchange            : null,
    removeEventListener : vi.fn<() => void>(),
    removeListener      : vi.fn<() => void>()
  })))
  vi.stubGlobal('requestAnimationFrame', vi.fn<(cb: FrameRequestCallback) => number>(cb => {
    rafQueue.push(cb)
    return rafQueue.length
  }))
  vi.stubGlobal('cancelAnimationFrame', vi.fn<(id: number) => void>())
})

afterEach(() => {
  delete document.documentElement.dataset.paused
  vi.unstubAllGlobals()
})

describe('ResultsScaling desktop stage and pillars', () => {
  it('renders the seven titled pillar tabs, desktop SVG stage, six dock cards, and two companion charts', () => {
    const wrapper = mount(ResultsScaling, { attachTo: document.body })

    expect(wrapper.findAll('[role="tab"]')).toHaveLength(7)
    expect(wrapper.find('.sb-stage svg').exists()).toBe(true)
    expect(wrapper.findAll('.sb-dock-btn')).toHaveLength(6)
    expect(wrapper.findAll('.sb-mini')).toHaveLength(2)
    expect(wrapper.find('.sb-dock-name').text()).toBe(STATISTICS[2]!.name)
  })

  it('switches the active pillar on click, hover, focus, and keyboard arrow navigation', async () => {
    const wrapper = mount(ResultsScaling, { attachTo: document.body })
    const tabs    = wrapper.findAll('[role="tab"]')

    await tabs[0]!.trigger('click')
    flushRaf(60)
    await wrapper.vm.$nextTick()
    expect(wrapper.find('.sb-dock-name').text()).toBe(STATISTICS[0]!.name)

    await tabs[0]!.trigger('keydown', { key: 'ArrowRight' })
    flushRaf(60)
    await wrapper.vm.$nextTick()
    expect(wrapper.find('.sb-dock-name').text()).toBe(STATISTICS[1]!.name)

    await tabs[1]!.trigger('keydown', { key: 'ArrowLeft' })
    await tabs[0]!.trigger('keydown', { key: 'Enter' })
    await tabs[4]!.trigger('mouseenter')
    await tabs[3]!.trigger('focus')
    await wrapper.vm.$nextTick()
    expect(wrapper.find('.sb-dock-name').text()).toBe(STATISTICS[3]!.name)
  })
})

describe('ResultsScaling dock, companion charts, and fixed-speed overlay', () => {
  it('toggles fixed-speed and pins or resets flock sizes from dock and companion panels', async () => {
    const wrapper = mount(ResultsScaling, { attachTo: document.body })
    const toggle  = wrapper.find('.sb-toggle')

    expect(toggle.text()).toBe('+ Fixed-speed')
    await toggle.trigger('click')
    expect(toggle.text()).toBe('Fixed-speed on')
    expect(wrapper.findAll('path[stroke-dasharray="5 4"]')).toHaveLength(6)

    const dockBtns = wrapper.findAll('.sb-dock-btn')
    await dockBtns[2]!.trigger('mouseenter')
    expect(dockBtns[2]!.attributes('data-active')).toBe('true')
    await dockBtns[2]!.trigger('mouseleave')
    await dockBtns[2]!.trigger('focus')
    expect(dockBtns[2]!.attributes('data-active')).toBe('true')
    await dockBtns[2]!.trigger('blur')

    await dockBtns[4]!.trigger('click')
    expect(dockBtns[4]!.attributes('aria-pressed')).toBe('true')
    await wrapper.findAll('.sb-toggle')[1]!.trigger('click')
    expect(wrapper.findAll('.sb-toggle')).toHaveLength(1)

    const miniHits = wrapper.findAll('.sb-mini svg rect')
    await miniHits[1]!.trigger('mouseenter')
    expect(wrapper.findAll('.sb-mini svg text').at(-1)!.text()).toMatch(/m\/s|%/u)
    await miniHits[1]!.trigger('click')
    expect(dockBtns[1]!.attributes('aria-pressed')).toBe('true')
    await miniHits[1]!.trigger('click')
    expect(dockBtns[1]!.attributes('aria-pressed')).toBe('false')
    await miniHits[1]!.trigger('mouseleave')
  })
})

describe('ResultsScaling magnetic reticle', () => {
  it('captures the nearest ribbon magnetically on pointermove and pins it on click', async () => {
    const wrapper = mount(ResultsScaling, { attachTo: document.body })
    const svg     = wrapper.find('.sb-stage svg')
    vi.spyOn(svg.element, 'getBoundingClientRect').mockReturnValue({
      bottom : 336,
      height : 336,
      left   : 0,
      right  : 688,
      toJSON : () => ({}),
      top    : 0,
      width  : 688,
      x      : 0,
      y      : 0
    })

    await svg.trigger('pointermove', { clientX: 62, clientY: 168 })
    expect(wrapper.find('.sb-reticle').exists()).toBe(true)
    await svg.trigger('click')
    expect(wrapper.findAll('.sb-toggle')).toHaveLength(2)

    await svg.trigger('pointermove', { clientX: 62, clientY: 5 })
    expect(wrapper.find('.sb-reticle').exists()).toBe(false)
    await svg.trigger('pointerleave')
  })
})

describe('ResultsScaling mobile stage and reduced motion', () => {
  it('rotates into the vertical stage below 620 px and honors reduced motion and pause', async () => {
    const wrapper = mount(ResultsScaling, { attachTo: document.body })
    vi.spyOn(wrapper.element, 'getBoundingClientRect').mockReturnValue({
      bottom : 400,
      height : 300,
      left   : 0,
      right  : 688,
      toJSON : () => ({}),
      top    : 100,
      width  : 688,
      x      : 0,
      y      : 100
    })

    window.dispatchEvent(new Event('scroll'))
    await wrapper.findAll('[role="tab"]')[6]!.trigger('click')
    document.documentElement.dataset.paused = ''
    await Promise.resolve()
    window.dispatchEvent(new Event('scroll'))
    flushRaf(2)

    reducedMotion = true
    const host    = wrapper.find('.sb-svg-host').element
    Object.defineProperty(host, 'clientWidth', { configurable: true, value: 360 })
    resizeCallback?.([], {} as ResizeObserver)
    await wrapper.vm.$nextTick()
    expect(wrapper.find('.sb-mobile-stage').exists()).toBe(true)

    await wrapper.find('.sb-toggle').trigger('click')
    const mobileTabs = wrapper.findAll('.sb-m-tab')
    await mobileTabs[5]!.trigger('click')
    await mobileTabs[5]!.trigger('focus')
    await mobileTabs[5]!.trigger('keydown', { key: 'ArrowRight' })
    const hitRects = wrapper.findAll('.sb-mobile-stage svg rect[fill="transparent"]')
    await hitRects[1]!.trigger('mouseenter')
    await hitRects[0]!.trigger('click')
    expect(wrapper.find('.sb-dock-name').text()).toBe(STATISTICS[0]!.name)
    wrapper.unmount()
  })
})
