// @vitest-environment happy-dom
import { Slider } from '@thermur/kit'
import { type VueWrapper, flushPromises } from '@vue/test-utils'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { DRONES } from '../../../docs/.vitepress/lib/lookout/flocks.ts'
import LookoutFlight from '../../../docs/.vitepress/theme/lookout.ts'
import { type Browser, RELEASED } from '../common/browser.ts'
import { refusal, served } from '../common/lookout.ts'
import { charted } from '../common/rules.ts'

/**
 * Mounts the Lookout 672 pixels across, its frames running, once its first
 * flight is in place.
 */
async function mounted(): Promise<{ stand: Browser; widget: VueWrapper }> {
  const { stand, widget } = charted(LookoutFlight, 672)
  await flushPromises()
  stand.see(true)
  stand.frames.run(2, 50)
  return { stand, widget }
}

/**
 * Reads the chips beside the flight, each its name and its value.
 */
const chips = (widget: VueWrapper): string[] => widget.findAll('.kit-chip').map(chip => chip.text())

/**
 * Lets go of the slider at `count` drones and waits for the flight it flies.
 */
async function commit(widget: VueWrapper, count: number): Promise<void> {
  widget.getComponent(Slider).vm.$emit('commit', count)
  await flushPromises()
}

/**
 * Presses the fire button.
 */
const fired = (widget: VueWrapper): Promise<void> => widget.get('.lookout-fire').trigger('click')

/**
 * Lets go of the slider at the fewest drones it sets.
 */
const resized = (widget: VueWrapper): Promise<void> => commit(widget, DRONES.min)

/**
 * Stubs `fetch` to hold each request until a case answers it, returning the
 * resolver of each answer under the address requested.
 */
function unanswered(): Map<string, (answer: Response) => void> {
  const answers = new Map<string, (answer: Response) => void>()
  vi.stubGlobal(
    'fetch',
    (address: string) =>
      new Promise<Response>(resolve => {
        answers.set(address, resolve)
      })
  )
  return answers
}

afterEach(() => {
  window.history.replaceState(null, '', '/')
  vi.unstubAllGlobals()
})

describe('the Lookout', () => {
  it('flies the plan’s flock in the page, its readings beside it', async () => {
    const { widget } = await mounted()
    const [drones, time, polarization, groups] = chips(widget)
    expect(drones).toBe(`Drones${DRONES.value.toLocaleString('en-US')}`)
    expect(time).toMatch(/^Time\d+\.\d s$/u)
    expect(polarization).toMatch(/^Polarization[01]\.\d\d$/u)
    expect(groups).toMatch(/^Groups\d+$/u)
  })

  it('names its slider for the flock’s size, marking the default on the track', async () => {
    const { widget } = await mounted()
    expect(widget.get('[role=slider]').attributes()).toMatchObject({
      'aria-label': 'Drones in the flock',
      'aria-valuemax': String(DRONES.max),
      'aria-valuemin': String(DRONES.min),
      'aria-valuetext': `${DRONES.value.toLocaleString('en-US')} drones, the default`
    })
    const share = (100 * (DRONES.value - DRONES.min)) / (DRONES.max - DRONES.min)
    expect(widget.get('.lookout-default').attributes('style')).toContain(`left: ${share}%`)
  })

  it('flies a size let go from its start', async () => {
    const { stand, widget } = await mounted()
    widget.getComponent(Slider).vm.$emit('change', 40)
    await widget.vm.$nextTick()
    expect(widget.get('[role=slider]').attributes('aria-valuenow')).toBe('40')
    await commit(widget, 40)
    expect(chips(widget)[0]).toBe('Drones40')
    expect(chips(widget)[1]).toBe('Time0.0 s')
    stand.frames.run(10, 50)
    expect(chips(widget)[1]).not.toBe('Time0.0 s')
  })
})

describe('the Lookout under `thermur watch`', () => {
  it('plays the flight `thermur watch` serves where the page was opened on one, the size let go last winning', async () => {
    window.history.replaceState(null, '', '/methods/lookout?flight=/flight')
    const answers = unanswered()
    const { widget } = charted(LookoutFlight, 672)
    answers.get(`/flight?drones=${DRONES.value}`)!(served(DRONES.value))
    await flushPromises()
    expect(chips(widget)[0]).toBe(`Drones${DRONES.value.toLocaleString('en-US')}`)
    widget.getComponent(Slider).vm.$emit('commit', 30)
    widget.getComponent(Slider).vm.$emit('commit', 20)
    await flushPromises()
    answers.get('/flight?drones=20')!(served(20))
    await flushPromises()
    answers.get('/flight?drones=30')!(served(30))
    await flushPromises()
    expect(chips(widget)[0]).toBe('Drones20')
  })
})

describe('the Lookout’s fire', () => {
  it('names its button for the fire, off to begin with', async () => {
    const { widget } = await mounted()
    expect(widget.get('.lookout-fire').attributes()).toMatchObject({
      'aria-label': 'Fire beneath the flock',
      'aria-pressed': 'false'
    })
  })

  it('flies the flock again from its start at each press, the size kept', async () => {
    const { stand, widget } = await mounted()
    await commit(widget, 40)
    stand.frames.run(10, 50)
    await widget.get('.lookout-fire').trigger('click')
    await flushPromises()
    expect(widget.get('.lookout-fire').attributes('aria-pressed')).toBe('true')
    expect(chips(widget).slice(0, 2)).toEqual(['Drones40', 'Time0.0 s'])
  })
})

describe('the Lookout’s fire under `thermur watch`', () => {
  it('asks `thermur watch` for the flight through the fire and back through clear air, from one size', async () => {
    window.history.replaceState(null, '', '/methods/lookout?flight=/flight')
    const asked = vi.fn<(address: string) => Promise<Response>>(() => Promise.resolve(served(DRONES.value)))
    vi.stubGlobal('fetch', asked)
    const { widget } = charted(LookoutFlight, 672)
    await flushPromises()
    await widget.get('.lookout-fire').trigger('click')
    await flushPromises()
    await widget.get('.lookout-fire').trigger('click')
    await flushPromises()
    expect(asked.mock.calls.map(([address]) => address)).toEqual([
      `/flight?drones=${DRONES.value}`,
      `/flight?drones=${DRONES.value}&fire=1`,
      `/flight?drones=${DRONES.value}`
    ])
  })

  it('keeps the fire lit through a size let go, asking `thermur watch` for the new size through the fire', async () => {
    window.history.replaceState(null, '', '/methods/lookout?flight=/flight')
    const asked = vi.fn<(address: string) => Promise<Response>>(() => Promise.resolve(served(40)))
    vi.stubGlobal('fetch', asked)
    const { widget } = charted(LookoutFlight, 672)
    await flushPromises()
    await widget.get('.lookout-fire').trigger('click')
    await commit(widget, 40)
    expect(asked.mock.calls.at(-1)?.[0]).toBe('/flight?drones=40&fire=1')
  })

  it('leaves the fire as it was where `thermur watch` refuses the flight through it', async () => {
    window.history.replaceState(null, '', '/methods/lookout?flight=/flight')
    const answers = new Map<string, Response>([
      [`/flight?drones=${DRONES.value}`, served(DRONES.value)],
      [`/flight?drones=${DRONES.value}&fire=1`, refusal()]
    ])
    vi.stubGlobal('fetch', (address: string) => Promise.resolve(answers.get(address)))
    const { widget } = charted(LookoutFlight, 672)
    await flushPromises()
    await widget.get('.lookout-fire').trigger('click')
    await flushPromises()
    expect(widget.get('.lookout-fire').attributes('aria-pressed')).toBe('false')
  })
})

describe('the Lookout where `thermur watch` refuses a size', () => {
  it('keeps the flight playing and the slider at its size, at the first flight and at a size let go', async () => {
    window.history.replaceState(null, '', '/methods/lookout?flight=/flight')
    const answers = new Map<string, Response>([[`/flight?drones=${DRONES.value}`, refusal()]])
    vi.stubGlobal('fetch', (address: string) => Promise.resolve(answers.get(address)))
    const { widget } = charted(LookoutFlight, 672)
    await flushPromises()
    expect(chips(widget)).toEqual(['Drones', 'Time', 'Polarization', 'Groups'])
    answers.set('/flight?drones=40', served(40))
    await commit(widget, 40)
    expect(chips(widget)[0]).toBe('Drones40')
    answers.set('/flight?drones=20', refusal())
    widget.getComponent(Slider).vm.$emit('change', 20)
    await commit(widget, 20)
    expect(chips(widget)[0]).toBe('Drones40')
    expect(widget.get('[role=slider]').attributes('aria-valuenow')).toBe('40')
  })
})

describe('the Lookout before its first flight arrives', () => {
  const lit = `/flight?drones=${DRONES.value}&fire=1`
  const plan = `Drones${DRONES.value.toLocaleString('en-US')}`
  const small = `/flight?drones=${DRONES.min}`

  it.for([
    { change: 'fire', press: fired, refused: lit, retried: served(DRONES.value), reading: plan },
    { change: 'fire', press: fired, refused: lit, retried: refusal(), reading: 'Drones' },
    { change: 'size', press: resized, refused: small, retried: served(DRONES.value), reading: plan }
  ])('retries the default once after a refused $change, reading “$reading”', async row => {
    window.history.replaceState(null, '', '/methods/lookout?flight=/flight')
    const first = Promise.withResolvers<Response>()
    const changed = Promise.withResolvers<Response>()
    const asked = vi
      .fn<(address: string) => Promise<Response>>()
      .mockReturnValueOnce(first.promise)
      .mockReturnValueOnce(changed.promise)
      .mockResolvedValueOnce(row.retried)
      .mockReturnValue(Promise.withResolvers<Response>().promise)
    vi.stubGlobal('fetch', asked)
    const { widget } = charted(LookoutFlight, 672)
    await row.press(widget)
    first.resolve(served(DRONES.value))
    await flushPromises()
    changed.resolve(refusal())
    await flushPromises()
    const address = `/flight?drones=${DRONES.value}`
    expect(asked.mock.calls.map(([path]) => path)).toEqual([address, row.refused, address])
    expect(widget.get('.lookout-fire').attributes('aria-pressed')).toBe('false')
    expect(chips(widget)[0]).toBe(row.reading)
  })

  it('plays the size let go in its place, however late the first flight comes', async () => {
    window.history.replaceState(null, '', '/methods/lookout?flight=/flight')
    const answers = unanswered()
    const { widget } = charted(LookoutFlight, 672)
    widget.getComponent(Slider).vm.$emit('commit', 20)
    await flushPromises()
    answers.get('/flight?drones=20')!(served(20))
    await flushPromises()
    answers.get(`/flight?drones=${DRONES.value}`)!(served(DRONES.value))
    await flushPromises()
    expect(chips(widget)[0]).toBe('Drones20')
  })
})

describe('the Lookout’s teardown', () => {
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
    await widget.get('.lookout-fire').trigger('click')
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

  it('leaves no listener, observer, animation frame, or canvas behind once it unmounts', async () => {
    const { stand, widget } = await mounted()
    stand.frames.run(3)
    expect(stand.held().canvases).toBe(1)
    widget.unmount()
    expect(stand.held()).toEqual(RELEASED)
  })

  it('draws nothing where it unmounts before its first flight is in place', async () => {
    const { stand, widget } = charted(LookoutFlight, 672)
    widget.unmount()
    await flushPromises()
    expect(stand.held()).toEqual(RELEASED)
  })
})
