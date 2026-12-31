// @vitest-environment happy-dom
import { type VueWrapper, flushPromises } from '@vue/test-utils'
import { afterEach, describe, expect, it, vi } from 'vitest'

import * as flight from '../../../docs/.vitepress/lib/lookout/flight.ts'
import { DRONES } from '../../../docs/.vitepress/lib/lookout/flocks.ts'
import { Flying } from '../../../docs/.vitepress/lib/lookout/flying.ts'
import LookoutFlight from '../../../docs/.vitepress/theme/lookout.ts'
import { counted, fired, lit, mounted, railing, resized, spoken, timed } from '../common/bench.ts'
import { RELEASED } from '../common/browser.ts'
import { refusal, served } from '../common/lookout.ts'
import { charted } from '../common/rules.ts'

/**
 * The address the Lookout asks `thermur watch` for the flight it opens on, a
 * set fire beneath its flock.
 */
const OPENING = `/flight?drones=${DRONES.start}&fire=1`
/**
 * The plan's flock as the rail shows its size.
 */
const PLAN = DRONES.value.toLocaleString('en-US')
/**
 * The flock the Lookout opens on as the rail shows its size.
 */
const START = DRONES.start.toLocaleString('en-US')

/**
 * Reads how far along the rail each size named beneath it hangs, as a share
 * of its length in percent.
 */
const hung = (widget: VueWrapper): number[] =>
  widget.findAll<HTMLElement>('.lookout-scale > span').map(mark => Number(mark.element.style.left.replace('%', '')))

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
  it('flies the flock it opens on in the page, its size on the rail and its time on the bench', async () => {
    const { widget } = await mounted()
    expect(counted(widget)).toBe(START)
    expect(widget.get('.lookout-response .lookout-value').text()).toMatch(/^Time \d+\.\d s$/u)
  })

  it('says what the diamond and the Neighbors key do under the flight, then what the lines shown join', async () => {
    const { widget } = await mounted()
    const caption = (): string => widget.get('.lookout-caption').text()
    const hidden = caption()
    await widget.findAll('.lookout-key')[1]!.trigger('click')
    expect(hidden).toBe(
      'Drag the diamond or use the Plume Bench to shape the fire above the fixed hearth. Neighbors draws blue ' +
        'lines from one marked drone to the flockmates it steers by. It only shows them; the flight stays the same.'
    )
    expect(caption()).toBe(
      'Drag the diamond or use the Plume Bench to shape the fire above the fixed hearth. Blue lines join the ' +
        'marked drone to the flockmates it steers by.'
    )
    expect(widget.find('.lookout-note').exists()).toBe(false)
  })
})

describe('the Lookout’s rail', () => {
  it('is named for the flock’s size, speaking the plan’s as the default once it stands there', async () => {
    const { widget } = await mounted()
    expect(widget.get('.lookout-rail [role=slider]').attributes()).toMatchObject({
      'aria-label': 'Drones in the flock',
      'aria-valuetext': `${START} drones`
    })
    await resized(widget, DRONES.value)
    expect(spoken(widget)).toBe(`${PLAN} drones, the default`)
  })

  it('hangs the sizes it names along a log scale, the default marked among them', async () => {
    const { widget } = await mounted()
    const [least, hundred, plan, most] = hung(widget)
    expect(widget.findAll('.lookout-scale > span').map(mark => mark.text())).toEqual([
      String(DRONES.min),
      '100',
      `${PLAN}Default`,
      DRONES.max.toLocaleString('en-US')
    ])
    expect(widget.get('.lookout-default').text()).toBe(`${PLAN}Default`)
    expect([least, most]).toEqual([0, 100])
    expect(plan! - hundred!).toBeCloseTo(
      (100 * Math.log10(DRONES.value / 100)) / Math.log10(DRONES.max / DRONES.min),
      9
    )
  })

  it('flies a size let go from its opening', async () => {
    const { stand, widget } = await mounted()
    railing(widget, 40)
    await flushPromises()
    expect([counted(widget), spoken(widget)]).toEqual(['40', '40 drones'])
    await resized(widget, 40)
    expect(timed(widget)).toBe(flight.OPENING.toFixed(1))
    stand.frames.run(10, 50)
    await flushPromises()
    expect(timed(widget)).not.toBe('0.0')
  })
})

describe('the Lookout under `thermur watch`', () => {
  it('plays the flight `thermur watch` serves where the page was opened on one, the size let go last winning', async () => {
    window.history.replaceState(null, '', '/methods/lookout?flight=/flight')
    const answers = unanswered()
    const { widget } = charted(LookoutFlight, 672)
    answers.get(OPENING)!(served(DRONES.start))
    await flushPromises()
    expect([counted(widget), timed(widget)]).toEqual([START, '0.5'])
    void resized(widget, 30)
    void resized(widget, 20)
    await flushPromises()
    answers.get('/flight?drones=20&fire=1')!(served(20))
    await flushPromises()
    answers.get('/flight?drones=30&fire=1')!(served(30))
    await flushPromises()
    expect(counted(widget)).toBe('20')
  })
})

describe('the Lookout’s fire', () => {
  it('names its capsule for the fire, on to begin with', async () => {
    const { widget } = await mounted()
    const capsule = widget.get('.lookout-fire')
    expect(capsule.attributes()).toMatchObject({ 'aria-label': 'Fire beneath the flock', 'aria-pressed': 'true' })
    expect(capsule.text()).toBe('Fire on')
  })

  it('flies the flock again from its opening at each press, the size kept', async () => {
    const { stand, widget } = await mounted()
    await resized(widget, 40)
    stand.frames.run(10, 50)
    await fired(widget)
    expect([lit(widget), widget.get('.lookout-fire').text()]).toEqual([false, 'Fire off'])
    expect([counted(widget), timed(widget)]).toEqual(['40', flight.OPENING.toFixed(1)])
  })
})

describe('the Lookout’s fire under `thermur watch`', () => {
  it('asks `thermur watch` for the flight through clear air and back through the fire, from one size', async () => {
    window.history.replaceState(null, '', '/methods/lookout?flight=/flight')
    const asked = vi.fn<(address: string) => Promise<Response>>(() => Promise.resolve(served(DRONES.start)))
    vi.stubGlobal('fetch', asked)
    const { widget } = charted(LookoutFlight, 672)
    await flushPromises()
    await fired(widget)
    await fired(widget)
    expect(asked.mock.calls.map(([address]) => address)).toEqual([OPENING, `/flight?drones=${DRONES.start}`, OPENING])
  })

  it('keeps the fire lit through a size let go, asking `thermur watch` for the new size through the fire', async () => {
    window.history.replaceState(null, '', '/methods/lookout?flight=/flight')
    const asked = vi.fn<(address: string) => Promise<Response>>(() => Promise.resolve(served(40)))
    vi.stubGlobal('fetch', asked)
    const { widget } = charted(LookoutFlight, 672)
    await flushPromises()
    await resized(widget, 40)
    expect(asked.mock.calls.at(-1)?.[0]).toBe('/flight?drones=40&fire=1')
  })

  it('leaves the fire as it was where `thermur watch` refuses the flight through it', async () => {
    window.history.replaceState(null, '', '/methods/lookout?flight=/flight')
    const asked = vi
      .fn<(address: string) => Promise<Response>>()
      .mockResolvedValueOnce(served(DRONES.start))
      .mockResolvedValueOnce(served(DRONES.start))
      .mockResolvedValueOnce(refusal())
    vi.stubGlobal('fetch', asked)
    const { widget } = charted(LookoutFlight, 672)
    await flushPromises()
    await fired(widget)
    await fired(widget)
    expect(asked.mock.calls.at(-1)?.[0]).toBe(OPENING)
    expect(lit(widget)).toBe(false)
  })
})

describe('the Lookout where `thermur watch` refuses a size', () => {
  it('keeps the flight playing and the rail at its size, at the first flight and at a size let go', async () => {
    window.history.replaceState(null, '', '/methods/lookout?flight=/flight')
    const answers = new Map<string, Response>([[OPENING, refusal()]])
    vi.stubGlobal('fetch', (address: string) => Promise.resolve(answers.get(address)))
    const { widget } = charted(LookoutFlight, 672)
    await flushPromises()
    expect([counted(widget), timed(widget)]).toEqual([START, '–'])
    answers.set('/flight?drones=40', served(40))
    await resized(widget, 40)
    expect([counted(widget), timed(widget)]).toEqual(['40', '0.5'])
    answers.set('/flight?drones=20', refusal())
    railing(widget, 20)
    await resized(widget, 20)
    expect([counted(widget), spoken(widget)]).toEqual(['40', '40 drones'])
  })
})

describe('the Lookout before its first flight arrives', () => {
  const clear = `/flight?drones=${DRONES.start}`
  const small = `/flight?drones=${DRONES.min}&fire=1`

  it.for([
    { burns: true, change: 'fire', flown: '0.5', press: fired, refused: clear, retried: served(DRONES.start) },
    { burns: false, change: 'fire', flown: '–', press: fired, refused: clear, retried: refusal() },
    { burns: true, change: 'size', flown: '0.5', press: resized, refused: small, retried: served(DRONES.start) }
  ])('retries the flight it opens on once after a refused $change, its time reading “$flown”', async row => {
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
    first.resolve(served(DRONES.start))
    await flushPromises()
    changed.resolve(refusal())
    await flushPromises()
    expect(asked.mock.calls.map(([path]) => path)).toEqual([OPENING, row.refused, OPENING])
    expect([lit(widget), counted(widget), timed(widget)]).toEqual([row.burns, START, row.flown])
  })

  it('plays the size let go in its place, however late the first flight comes', async () => {
    window.history.replaceState(null, '', '/methods/lookout?flight=/flight')
    const answers = unanswered()
    const { widget } = charted(LookoutFlight, 672)
    await resized(widget, 20)
    answers.get('/flight?drones=20&fire=1')!(served(20))
    await flushPromises()
    answers.get(OPENING)!(served(DRONES.start))
    await flushPromises()
    expect([counted(widget), timed(widget)]).toEqual(['20', '0.5'])
  })
})

describe('the Lookout’s teardown', () => {
  it('aborts superseded requests and the last pending flight on unmount', async () => {
    window.history.replaceState(null, '', '/methods/lookout?flight=/flight')
    const signals: AbortSignal[] = []
    vi.stubGlobal('fetch', (_address: string, { signal }: { signal: AbortSignal }) => {
      signals.push(signal)
      return new Promise<Response>((_resolve, reject) => {
        signal.addEventListener('abort', () => reject(signal.reason), { once: true })
      })
    })
    const { widget } = charted(LookoutFlight, 672)
    await resized(widget, DRONES.max)
    expect(signals.map(signal => signal.aborted)).toEqual([true, false])
    expect(spoken(widget)).toBe(`${DRONES.max.toLocaleString('en-US')} drones`)
    widget.unmount()
    await flushPromises()
    expect(signals.every(signal => signal.aborted)).toBe(true)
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

describe('the Lookout’s opening', () => {
  it('first shows its flight with the opening flown, about the one roost its plane holds', async () => {
    const perched = vi.spyOn(Flying.prototype, 'roost')
    const { widget } = await mounted()
    expect(Number(timed(widget))).toBeGreaterThanOrEqual(flight.OPENING)
    expect(new Set(perched.mock.calls.map(String)).size).toBe(1)
    perched.mockRestore()
  })
})
