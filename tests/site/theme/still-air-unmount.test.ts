// @vitest-environment happy-dom
import { type VueWrapper, mount } from '@vue/test-utils'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import ResultsScaling from '../../../docs/.vitepress/theme/still-air.ts'

const frames = new Set<number>()
const watched = new Set<Element>()
let requested = 0

class WatchingResizeObserver {
  private readonly targets: Element[] = []

  public disconnect(): void {
    for (const target of this.targets) watched.delete(target)
  }

  public observe(target: Element): void {
    this.targets.push(target)
    watched.add(target)
  }
}

const mounted = (): VueWrapper => mount(ResultsScaling, { attachTo: document.body })

/**
 * Sets the page's pause, resolving once its observers have heard of it, those
 * registered before this call first.
 */
const turned = (paused: boolean): Promise<void> =>
  new Promise(heard => {
    const observer = new MutationObserver(() => {
      observer.disconnect()
      heard()
    })
    observer.observe(document.documentElement, { attributeFilter: ['data-paused'] })
    document.documentElement.dataset.paused = String(paused)
  })

beforeEach(() => {
  frames.clear()
  watched.clear()
  vi.stubGlobal('ResizeObserver', WatchingResizeObserver)
  vi.stubGlobal('requestAnimationFrame', () => {
    requested += 1
    frames.add(requested)
    return requested
  })
  vi.stubGlobal('cancelAnimationFrame', (frame: number) => void frames.delete(frame))
})

afterEach(() => {
  delete document.documentElement.dataset.paused
})

describe('ResultsScaling once unmounted', () => {
  it('cancels the spotlight’s glide in flight', async () => {
    const wrapper = mounted()
    await wrapper.findAll('[role="tab"]')[6]!.trigger('click')
    expect(frames.size).toBe(1)

    wrapper.unmount()

    expect(frames.size).toBe(0)
  })

  it('stops listening for scroll', () => {
    const added = vi.spyOn(window, 'addEventListener')
    const removed = vi.spyOn(window, 'removeEventListener')
    const wrapper = mounted()
    const [, listener] = added.mock.calls.find(([type]) => type === 'scroll')!

    wrapper.unmount()

    expect(removed).toHaveBeenCalledWith('scroll', listener)
  })

  it('stops following the page’s pause', async () => {
    await turned(true)
    mounted().unmount()

    await turned(false)

    expect(frames.size).toBe(0)
  })

  it('stops watching its own width', () => {
    const wrapper = mounted()
    expect(watched.size).toBe(1)

    wrapper.unmount()

    expect(watched.size).toBe(0)
  })
})
