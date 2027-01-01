// @vitest-environment happy-dom
import { Radios } from '@thermur/kit'
import { type VueWrapper, flushPromises } from '@vue/test-utils'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { PLUME } from '../../../docs/.vitepress/lib/lookout/crest.ts'
import { DRONES } from '../../../docs/.vitepress/lib/lookout/flocks.ts'
import LookoutFlight from '../../../docs/.vitepress/theme/lookout.ts'
import { counted, fired, key, lit, resized, slider, spoken, timed, watched } from '../common/bench.ts'
import { RELEASED } from '../common/browser.ts'
import { refusal, served } from '../common/lookout.ts'
import { charted } from '../common/rules.ts'

/**
 * Moves the slider `breadth` to one breadth as a drag does, a pointer pressed
 * first where the drag `begins` there.
 */
async function dragging(breadth: VueWrapper, begins: boolean): Promise<void> {
  if (begins) await breadth.trigger('pointerdown')
  breadth.vm.$emit('change', 150)
  await flushPromises()
}

/**
 * Steps the slider `breadth` up by its arrow key, newly pressed where the
 * press `begins` there and otherwise repeating while held down.
 */
async function keying(breadth: VueWrapper, begins: boolean): Promise<void> {
  await breadth.get('[role=slider]').trigger('keydown', { key: 'ArrowUp', repeat: !begins })
  await flushPromises()
}

/**
 * Reads the flock's order with its unit and the flock's time, as the bench
 * shows them.
 */
const read = (widget: VueWrapper): { order: string | undefined; response: string } => ({
  order: widget.get('.lookout-dial[aria-label=Order]').attributes('aria-valuetext'),
  response: widget.get('.lookout-response .lookout-value').text()
})

/**
 * The address the Lookout asks `thermur watch` for the flock it opens on in
 * clear air.
 */
const CLEAR = `/flight?drones=${DRONES.start}`
/**
 * The address it asks for the flight it opens on, a set fire beneath that
 * flock.
 */
const OPENING = `${CLEAR}&fire=1`

/**
 * Lets go of the rail at the size the Lookout opens on.
 */
const restored = (widget: VueWrapper): Promise<void> => resized(widget, DRONES.start)

afterEach(() => {
  window.history.replaceState(null, '', '/')
  vi.unstubAllGlobals()
})

it('opens with Twin on and hides and restores the comparison without requesting another flight', async () => {
  const { asked, widget } = await watched()
  const twin = key(widget, 'Twin')
  expect(twin.attributes('aria-pressed')).toBe('true')
  expect(widget.get('[aria-label=Apart]').attributes('aria-valuetext')).toBe('0.0 m')
  await twin.trigger('click')
  expect(twin.attributes('aria-pressed')).toBe('false')
  expect(widget.get('.lookout-bows').text()).toContain('Twin off')
  await twin.trigger('click')
  expect(widget.get('[aria-label=Apart]').attributes('aria-valuetext')).toBe('0.0 m')
  expect(asked).toHaveLength(1)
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

describe('the fire capsule', () => {
  it('reverses the first press even when the second arrives before the capsule updates', async () => {
    window.history.replaceState(null, '', '/methods/lookout?flight=/flight')
    const asked = vi.fn<(address: string) => Promise<Response>>(() => Promise.resolve(served(DRONES.start)))
    vi.stubGlobal('fetch', asked)
    const { widget } = charted(LookoutFlight, 672)
    await flushPromises()
    const capsule = widget.get<HTMLButtonElement>('.lookout-fire')
    capsule.element.click()
    capsule.element.click()
    await flushPromises()
    expect(asked.mock.calls.map(([path]) => path)).toEqual([OPENING, CLEAR, OPENING])
    expect(lit(widget)).toBe(true)
  })
})

describe('a change `thermur watch` refuses', () => {
  it.for([
    { change: 'fire put out and set', changed: `${DRONES.start}`, first: fired, second: fired },
    { change: 'size moved and moved back', changed: `${DRONES.min}&fire=1`, first: resized, second: restored }
  ])('requests the flight it opens on once more where a $change before the first flight fails', async row => {
    window.history.replaceState(null, '', '/methods/lookout?flight=/flight')
    const held = Promise.withResolvers<Response>().promise
    const asked = vi
      .fn<(address: string) => Promise<Response>>()
      .mockReturnValueOnce(held)
      .mockReturnValueOnce(held)
      .mockResolvedValueOnce(refusal())
      .mockResolvedValue(served(DRONES.start))
    vi.stubGlobal('fetch', asked)
    const { widget } = charted(LookoutFlight, 672)
    await row.first(widget)
    await row.second(widget)
    await flushPromises()
    const paths = asked.mock.calls.map(([path]) => path)
    expect(paths).toEqual([OPENING, `/flight?drones=${row.changed}`, OPENING, OPENING])
    expect([lit(widget), counted(widget), timed(widget)]).toEqual([true, DRONES.start.toLocaleString('en-US'), '0.5'])
  })

  it('does not retry a default flight that already failed before the change', async () => {
    window.history.replaceState(null, '', '/methods/lookout?flight=/flight')
    const asked = vi
      .fn<(address: string) => Promise<Response>>()
      .mockResolvedValueOnce(refusal())
      .mockResolvedValueOnce(refusal())
      .mockImplementation(() => Promise.resolve(served(DRONES.value)))
    vi.stubGlobal('fetch', asked)
    const { widget } = charted(LookoutFlight, 672)
    await flushPromises()
    await fired(widget)
    expect(asked).toHaveBeenCalledTimes(2)
    expect(lit(widget)).toBe(false)
  })
})

describe('a fire still in transit', () => {
  it('reads the order and the time of the flight still playing, under “Clear” until the fire’s flight arrives', async () => {
    window.history.replaceState(null, '', '/methods/lookout?flight=/flight')
    const answer = Promise.withResolvers<Response>()
    const asked = vi
      .fn<(address: string) => Promise<Response>>()
      .mockResolvedValueOnce(served(DRONES.start))
      .mockResolvedValueOnce(served(DRONES.start))
      .mockReturnValueOnce(answer.promise)
    vi.stubGlobal('fetch', asked)
    const { stand, widget } = charted(LookoutFlight, 672)
    await flushPromises()
    await fired(widget)
    stand.see(true)
    stand.frames.run(8, 50)
    await flushPromises()
    const playing = read(widget)
    await fired(widget)
    const pressed = read(widget)
    answer.resolve(served(DRONES.value))
    await flushPromises()
    expect([lit(widget), pressed]).toEqual([true, playing])
    expect([playing.order, read(widget).order]).toEqual([
      expect.stringMatching(/ Clear$/u),
      expect.stringMatching(/ Fire$/u)
    ])
  })
})

describe('a refusal during playback', () => {
  it('leaves the flight playing where it refuses the fire', async () => {
    window.history.replaceState(null, '', '/methods/lookout?flight=/flight')
    const asked = vi
      .fn<(address: string) => Promise<Response>>()
      .mockResolvedValueOnce(served(DRONES.start))
      .mockResolvedValueOnce(served(DRONES.start))
      .mockResolvedValueOnce(refusal())
      .mockResolvedValue(served(DRONES.start))
    vi.stubGlobal('fetch', asked)
    const { stand, widget } = charted(LookoutFlight, 672)
    await flushPromises()
    await fired(widget)
    // A served flight two frames long ends within one reading at twice its speed.
    widget.getComponent(Radios).vm.$emit('change', '1')
    stand.see(true)
    const start = timed(widget)
    stand.frames.run(8, 50)
    await flushPromises()
    const before = timed(widget)
    expect(before).not.toBe(start)
    await fired(widget)
    expect(asked).toHaveBeenCalledTimes(3)
    expect(timed(widget)).toBe(before)
    stand.frames.run(8, 50)
    await flushPromises()
    expect(timed(widget)).not.toBe(before)
  })

  it('puts a slider back where it refuses the fire the slider sets, asking no more while the slider rests there', async () => {
    window.history.replaceState(null, '', '/methods/lookout?flight=/flight')
    const asked = vi
      .fn<(address: string) => Promise<Response>>()
      .mockResolvedValueOnce(served(DRONES.start))
      .mockResolvedValueOnce(served(DRONES.start))
      .mockImplementation(() => Promise.resolve(refusal()))
    vi.stubGlobal('fetch', asked)
    const { widget } = charted(LookoutFlight, 672)
    await flushPromises()
    await fired(widget)
    const breadth = slider(widget, 'Plume breadth')
    breadth.vm.$emit('change', 150)
    await flushPromises()
    breadth.vm.$emit('change', 150)
    await flushPromises()
    expect(asked).toHaveBeenCalledTimes(3)
    expect(lit(widget)).toBe(false)
    expect(breadth.props()).toMatchObject({ value: PLUME.breadth * 100 })
  })
})

describe('a shape refused during playback', () => {
  it.for([
    { begun: 'the next drag', held: 'one drag rests on it', move: dragging },
    { begun: 'the next key press', held: 'one key is held down on it', move: keying }
  ])('is asked for again at $begun, and not while $held', async ({ move }) => {
    window.history.replaceState(null, '', '/methods/lookout?flight=/flight')
    const asked = vi
      .fn<(address: string) => Promise<Response>>()
      .mockResolvedValueOnce(served(DRONES.start))
      .mockResolvedValueOnce(served(DRONES.start))
      .mockImplementation(() => Promise.resolve(refusal()))
    vi.stubGlobal('fetch', asked)
    const { widget } = charted(LookoutFlight, 672)
    await flushPromises()
    await fired(widget)
    const breadth = slider(widget, 'Plume breadth')
    await move(breadth, true)
    await move(breadth, false)
    const held = asked.mock.calls.length
    await move(breadth, true)
    expect([held, asked.mock.calls.length, lit(widget)]).toEqual([3, 4, false])
  })
})

describe('the fire beneath a served flock', () => {
  it('keeps the fire lit where `thermur watch` refuses a later size', async () => {
    window.history.replaceState(null, '', '/methods/lookout?flight=/flight')
    const asked = vi
      .fn<(address: string) => Promise<Response>>()
      .mockResolvedValueOnce(served(DRONES.start))
      .mockResolvedValueOnce(refusal())
    vi.stubGlobal('fetch', asked)
    const { widget } = charted(LookoutFlight, 672)
    await flushPromises()
    await resized(widget)
    expect([asked.mock.calls.length, lit(widget)]).toEqual([2, true])
  })

  it('keeps the fire and the size last set where the flight before them is canceled', async () => {
    window.history.replaceState(null, '', '/methods/lookout?flight=/flight')
    const canceled = Promise.withResolvers<Response>()
    const asked = vi
      .fn<(address: string, options: RequestInit) => Promise<Response>>()
      .mockResolvedValueOnce(served(DRONES.start))
      .mockResolvedValueOnce(served(DRONES.start))
      .mockImplementationOnce((_, { signal }) => {
        signal!.addEventListener('abort', () => canceled.reject(new Error('canceled')))
        return canceled.promise
      })
      .mockResolvedValueOnce(served(DRONES.min))
    vi.stubGlobal('fetch', asked)
    const { widget } = charted(LookoutFlight, 672)
    await flushPromises()
    await fired(widget)
    await fired(widget)
    await resized(widget)
    expect([lit(widget), spoken(widget)]).toEqual([true, `${DRONES.min} drones`])
  })
})
