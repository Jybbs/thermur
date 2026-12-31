// @vitest-environment happy-dom
import { flushPromises } from '@vue/test-utils'
import { type Mock, afterEach, describe, expect, it, vi } from 'vitest'
import { watch } from 'vue'

import { PLUME } from '../../../../docs/.vitepress/lib/lookout/blaze.ts'
import { Deck } from '../../../../docs/.vitepress/lib/lookout/deck.ts'
import { DRONES } from '../../../../docs/.vitepress/lib/lookout/flocks.ts'
import model from '../../../../docs/.vitepress/lib/rendered/composite.json' with { type: 'json' }
import { type Browser, RELEASED, box, browser } from '../../common/browser.ts'
import { served } from '../../common/lookout.ts'

/**
 * The frames between a reading and the third after it, each one step of the
 * flight long, a reading falling on every thirteenth.
 */
const FRAMES = 27

/**
 * A plume taller and narrower than the one a fire opens in, leaning west.
 */
const SHAPED = { breadth_m: 250, height_m: 900, lean_deg: -12 }

/**
 * Builds a deck of the fewest drones over the stand-in browser, not yet
 * drawing.
 */
function decked(): { deck: Deck; stand: Browser } {
  const stand = browser()
  const deck = new Deck()
  deck.size.value = DRONES.min
  return { deck, stand }
}

/**
 * Mounts a deck of the fewest drones once its first flight is in place, its
 * frames running, flown in the page or served by `thermur watch` at `flight`.
 */
async function mounted(flight?: string): Promise<{ deck: Deck; stand: Browser }> {
  if (flight !== undefined) window.history.replaceState(null, '', `/methods/lookout?flight=${flight}`)
  const { deck, stand } = decked()
  deck.mount(box('lookout-stage'))
  await flushPromises()
  stand.see(true)
  return { deck, stand }
}

/**
 * Stands in for `thermur watch`, answering every request with a flight of the
 * fewest drones and recording each address asked.
 */
function watching(): Mock<(address: string) => Promise<Response>> {
  const asked = vi.fn<(address: string) => Promise<Response>>(() => Promise.resolve(served(DRONES.min)))
  vi.stubGlobal('fetch', asked)
  return asked
}

afterEach(() => {
  window.history.replaceState(null, '', '/')
})

describe('Deck', () => {
  it('opens on the plan’s flock in clear air, at the flight’s own speed, in the plume a fire opens in', () => {
    const deck = new Deck()
    expect([deck.size.value, deck.fire.value, deck.pace.value, deck.marked.value, deck.plume.value]).toEqual([
      DRONES.value,
      false,
      1,
      false,
      PLUME
    ])
  })

  it('hands on each reading of the flight, written over one record', async () => {
    const { deck, stand } = await mounted()
    const seen: number[] = []
    watch(deck.reading, reading => seen.push(reading!.seconds), { flush: 'sync' })
    stand.frames.run(FRAMES, model.plan.step_s * 1000)
    expect(seen).toHaveLength(3)
    expect(seen.at(-1)).toBeCloseTo(FRAMES * model.plan.step_s, 9)
  })

  it('releases every listener, observer, frame, and canvas once destroyed', async () => {
    const { deck, stand } = await mounted()
    stand.frames.run(3)
    deck.destroy()
    expect(stand.held()).toEqual(RELEASED)
  })
})

describe('Deck’s speed', () => {
  it.each([1, 2, 4])('plays the flight %s times as fast', async pace => {
    const { deck, stand } = await mounted()
    deck.quicken(pace)
    stand.frames.run(FRAMES, model.plan.step_s * 1000)
    expect(deck.reading.value!.seconds).toBeCloseTo(FRAMES * model.plan.step_s * pace, 9)
  })

  it('plays the first flight at a speed set before it arrives', async () => {
    const { deck, stand } = decked()
    deck.mount(box('lookout-stage'))
    deck.quicken(2)
    await flushPromises()
    stand.see(true)
    stand.frames.run(FRAMES, model.plan.step_s * 1000)
    expect(deck.reading.value!.seconds).toBeCloseTo(FRAMES * model.plan.step_s * 2, 9)
  })
})

describe('Deck’s plume', () => {
  it('sets the fire by flying the flock again where a shape is given to a plume not yet set', async () => {
    const asked = watching()
    const { deck } = await mounted('/flight')
    deck.shape(SHAPED)
    await flushPromises()
    expect(asked.mock.calls.map(([address]) => address)).toEqual([
      `/flight?drones=${DRONES.min}`,
      `/flight?drones=${DRONES.min}&fire=1`
    ])
    expect([deck.fire.value, deck.plume.value]).toEqual([true, SHAPED])
  })

  it('shapes the plume of a set fire with the flight left playing', async () => {
    const asked = watching()
    const { deck, stand } = await mounted('/flight')
    await deck.fly(DRONES.min, true)
    stand.frames.run(FRAMES, model.plan.step_s * 1000)
    const flown = deck.reading.value!.seconds
    deck.shape(SHAPED)
    await flushPromises()
    expect(asked).toHaveBeenCalledTimes(2)
    expect([deck.plume.value, deck.reading.value!.seconds]).toEqual([SHAPED, flown])
  })
})

describe('Deck’s neighbor lines', () => {
  it('shows and hides them over a flight flown in the page, which names its senders', async () => {
    const { deck } = await mounted()
    const shown = [true, false].map(marked => {
      deck.trace(marked)
      return deck.marked.value
    })
    expect([deck.ranked.value, ...shown]).toEqual([true, true, false])
  })

  it('keeps them hidden over a flight `thermur watch` serves, which names none', async () => {
    watching()
    const { deck } = await mounted('/flight')
    deck.trace(true)
    expect([deck.ranked.value, deck.marked.value]).toEqual([false, false])
  })
})
