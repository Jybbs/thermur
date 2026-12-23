// @vitest-environment happy-dom
import { Slider } from '@thermur/kit'
import { type VueWrapper, flushPromises } from '@vue/test-utils'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { DRONES } from '../../../docs/.vitepress/lib/lookout/flocks.ts'
import LookoutFlight from '../../../docs/.vitepress/theme/lookout.ts'
import { refusal, served } from '../common/lookout.ts'
import { charted } from '../common/rules.ts'

/**
 * Presses the fire button.
 */
const fired = (widget: VueWrapper): Promise<void> => widget.get('.lookout-fire').trigger('click')

/**
 * Lets go of the slider at the fewest drones it sets and waits for the flight
 * it flies.
 */
async function resized(widget: VueWrapper): Promise<void> {
  widget.getComponent(Slider).vm.$emit('commit', DRONES.min)
  await flushPromises()
}

afterEach(() => {
  window.history.replaceState(null, '', '/')
  vi.unstubAllGlobals()
})

describe('the fire beneath a served flock', () => {
  it('keeps the fire lit where `thermur watch` refuses a later size', async () => {
    window.history.replaceState(null, '', '/methods/lookout?flight=/flight')
    const asked = vi
      .fn<(address: string) => Promise<Response>>()
      .mockResolvedValueOnce(served(DRONES.value))
      .mockResolvedValueOnce(served(DRONES.value))
      .mockResolvedValueOnce(refusal())
    vi.stubGlobal('fetch', asked)
    const { widget } = charted(LookoutFlight, 672)
    await flushPromises()
    await fired(widget)
    await flushPromises()
    await resized(widget)
    expect(widget.get('.lookout-fire').attributes('aria-pressed')).toBe('true')
  })

  it('keeps the fire and the size last set where the flight before them is canceled', async () => {
    window.history.replaceState(null, '', '/methods/lookout?flight=/flight')
    const canceled = Promise.withResolvers<Response>()
    const asked = vi
      .fn<(address: string, options: RequestInit) => Promise<Response>>()
      .mockResolvedValueOnce(served(DRONES.value))
      .mockImplementationOnce((_, { signal }) => {
        signal!.addEventListener('abort', () => canceled.reject(new Error('canceled')))
        return canceled.promise
      })
      .mockResolvedValueOnce(served(DRONES.min))
    vi.stubGlobal('fetch', asked)
    const { widget } = charted(LookoutFlight, 672)
    await flushPromises()
    await fired(widget)
    await resized(widget)
    expect(widget.get('.lookout-fire').attributes('aria-pressed')).toBe('true')
    expect(widget.get('[role=slider]').attributes('aria-valuenow')).toBe(String(DRONES.min))
  })
})
