// @vitest-environment happy-dom
import { Slider } from '@thermur/kit'
import { type VueWrapper, flushPromises } from '@vue/test-utils'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { DRONES } from '../../../docs/.vitepress/lib/lookout/flocks.ts'
import LookoutFlight from '../../../docs/.vitepress/theme/lookout.ts'
import { RELEASED } from '../common/browser.ts'
import { fired, refusal, served } from '../common/lookout.ts'
import { charted } from '../common/rules.ts'

/**
 * Lets go of the slider at `count` drones, the fewest it sets by default, and
 * waits for the flight it flies.
 */
async function resized(widget: VueWrapper, count: number = DRONES.min): Promise<void> {
  widget.getComponent(Slider).vm.$emit('commit', count)
  await flushPromises()
}

/**
 * Lets go of the slider at its default.
 */
const restored = (widget: VueWrapper): Promise<void> => resized(widget, DRONES.value)

afterEach(() => {
  window.history.replaceState(null, '', '/')
  vi.unstubAllGlobals()
})

describe('the Lookout left while a fire is in transit', () => {
  it('cancels a replaced flight and the last one on leaving, reading neither late answer', async () => {
    window.history.replaceState(null, '', '/methods/lookout?flight=/flight')
    const first = Promise.withResolvers<Response>()
    const next = Promise.withResolvers<Response>()
    const asked = vi
      .fn<(address: string, options: RequestInit) => Promise<Response>>()
      .mockReturnValueOnce(first.promise)
      .mockReturnValueOnce(next.promise)
    vi.stubGlobal('fetch', asked)
    const { stand, widget } = charted(LookoutFlight, 672)
    await fired(widget)
    const signals = asked.mock.calls.map(([, options]) => options.signal!)
    expect(signals.map(signal => signal.aborted)).toEqual([true, false])
    widget.unmount()
    expect(signals[1]!.aborted).toBe(true)
    const clear = served(DRONES.value)
    const fire = served(DRONES.value)
    first.resolve(clear)
    next.resolve(fire)
    await flushPromises()
    expect(clear.bodyUsed).toBe(false)
    expect(fire.bodyUsed).toBe(false)
    expect(stand.held()).toEqual(RELEASED)
  })
})

describe('the fire button', () => {
  it('is described by the line beside it saying the flock reads no heat', () => {
    vi.stubGlobal('fetch', vi.fn())
    const { widget } = charted(LookoutFlight, 672)
    const id = widget.get('.lookout-fire').attributes('aria-describedby')
    expect(widget.get(`#${id}`).text()).toMatch(/reads no heat.*flies the same with the fire set or not/u)
  })

  it('reverses the first press even when the second arrives before the button updates', async () => {
    window.history.replaceState(null, '', '/methods/lookout?flight=/flight')
    const asked = vi.fn<(address: string) => Promise<Response>>(() => Promise.resolve(served(DRONES.value)))
    vi.stubGlobal('fetch', asked)
    const { widget } = charted(LookoutFlight, 672)
    await flushPromises()
    const button = widget.get<HTMLButtonElement>('.lookout-fire')
    button.element.click()
    button.element.click()
    await flushPromises()
    const plan = `/flight?drones=${DRONES.value}`
    expect(asked.mock.calls.map(([path]) => path)).toEqual([plan, `${plan}&fire=1`, plan])
    expect(button.attributes('aria-pressed')).toBe('false')
  })
})

describe('a change `thermur watch` refuses', () => {
  it.for([
    { change: 'fire set and unset', changed: `${DRONES.value}&fire=1`, first: fired, second: fired },
    { change: 'size moved and moved back', changed: `${DRONES.min}`, first: resized, second: restored }
  ])('requests the default once more where a $change before the first flight fails', async row => {
    window.history.replaceState(null, '', '/methods/lookout?flight=/flight')
    const held = Promise.withResolvers<Response>().promise
    const asked = vi
      .fn<(address: string) => Promise<Response>>()
      .mockReturnValueOnce(held)
      .mockReturnValueOnce(held)
      .mockResolvedValueOnce(refusal())
      .mockResolvedValue(served(DRONES.value))
    vi.stubGlobal('fetch', asked)
    const { widget } = charted(LookoutFlight, 672)
    await row.first(widget)
    await row.second(widget)
    await flushPromises()
    const plan = `/flight?drones=${DRONES.value}`
    const paths = asked.mock.calls.map(([path]) => path)
    expect(paths).toEqual([plan, `/flight?drones=${row.changed}`, plan, plan])
    expect(widget.get('.kit-chip').text()).toBe(`Drones${DRONES.value.toLocaleString('en-US')}`)
  })

  it('does not retry a default flight that already failed before the change', async () => {
    window.history.replaceState(null, '', '/methods/lookout?flight=/flight')
    const asked = vi.fn<(address: string) => Promise<Response>>(() => Promise.resolve(refusal()))
    vi.stubGlobal('fetch', asked)
    const { widget } = charted(LookoutFlight, 672)
    await flushPromises()
    await fired(widget)
    await flushPromises()
    expect(asked).toHaveBeenCalledTimes(2)
    expect(widget.get('.lookout-fire').attributes('aria-pressed')).toBe('false')
  })
})

describe('a refusal during playback', () => {
  it('leaves the flight playing where it refuses the fire', async () => {
    window.history.replaceState(null, '', '/methods/lookout?flight=/flight')
    const asked = vi
      .fn<(address: string) => Promise<Response>>()
      .mockResolvedValueOnce(served(DRONES.value))
      .mockResolvedValueOnce(refusal())
      .mockResolvedValue(served(DRONES.value))
    vi.stubGlobal('fetch', asked)
    const { stand, widget } = charted(LookoutFlight, 672)
    await flushPromises()
    stand.see(true)
    const time = widget.findAll('.kit-chip')[1]!
    const start = time.text()
    stand.frames.run(8, 50)
    const before = time.text()
    expect(before).not.toBe(start)
    await fired(widget)
    await flushPromises()
    expect(asked).toHaveBeenCalledTimes(2)
    expect(time.text()).toBe(before)
    stand.frames.run(8, 50)
    expect(time.text()).not.toBe(before)
  })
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
