// @vitest-environment happy-dom
import { flushPromises } from '@vue/test-utils'
import { type Mock, afterEach, describe, expect, it, vi } from 'vitest'
import { watch } from 'vue'

import { PLUME } from '../../../../docs/.vitepress/lib/lookout/blaze.ts'
import { crest } from '../../../../docs/.vitepress/lib/lookout/crest.ts'
import { Deck } from '../../../../docs/.vitepress/lib/lookout/deck.ts'
import { DRONES } from '../../../../docs/.vitepress/lib/lookout/flocks.ts'
import model from '../../../../docs/.vitepress/lib/rendered/composite.json' with { type: 'json' }
import { type Browser, RELEASED, box, browser } from '../../common/browser.ts'
import { licks, refusal, rings, served } from '../../common/lookout.ts'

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
 * The same plume standing straight over the hearth.
 */
const UPRIGHT = { ...SHAPED, lean_deg: 0 }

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

  it('draws the plume of a set fire in the shape it is given, at once', async () => {
    watching()
    const { deck, stand } = await mounted('/flight')
    await deck.fly(DRONES.min, true)
    stand.frames.run(FRAMES, model.plan.step_s * 1000)
    deck.shape(SHAPED)
    const { x, y } = crest(SHAPED, deck.reading.value!.view)
    expect(stand.context['lineTo']!.mock.calls).toContainEqual([x, y])
  })
})

describe('Deck’s flame', () => {
  it('lights only once the flight flown through the fire arrives, whatever is set meanwhile', async () => {
    const asked = watching()
    const { deck, stand } = await mounted('/flight')
    const answer = Promise.withResolvers<Response>()
    asked.mockReturnValueOnce(answer.promise)
    void deck.fly(DRONES.min, true)
    deck.quicken(2)
    stand.frames.run(FRAMES, model.plan.step_s * 1000)
    const early = licks(stand)
    answer.resolve(served(DRONES.min))
    await flushPromises()
    stand.frames.run(FRAMES, model.plan.step_s * 1000)
    expect([early, licks(stand) > 0]).toEqual([0, true])
  })
})

describe('a shape `thermur watch` refuses', () => {
  it('puts the plume, the size, and the fire back as they were', async () => {
    const asked = watching()
    const { deck } = await mounted('/flight')
    asked.mockResolvedValueOnce(refusal())
    deck.shape(SHAPED)
    const moved = deck.plume.value
    await flushPromises()
    expect([moved, deck.plume.value, deck.size.value, deck.fire.value]).toEqual([SHAPED, PLUME, DRONES.min, false])
  })

  it.each([
    { flights: 2, plume: { ...SHAPED }, rest: 'the shape refused' },
    { flights: 3, plume: UPRIGHT, rest: 'another shape' }
  ])('has asked for $flights flights once a drag rests on $rest', async ({ flights, plume }) => {
    const asked = watching()
    const { deck } = await mounted('/flight')
    asked.mockResolvedValueOnce(refusal())
    deck.shape(SHAPED)
    await flushPromises()
    deck.shape(plume)
    await flushPromises()
    expect(asked).toHaveBeenCalledTimes(flights)
  })

  it('is asked for again once a fire has been set and put out', async () => {
    const asked = watching()
    const { deck } = await mounted('/flight')
    asked.mockResolvedValueOnce(refusal())
    deck.shape(SHAPED)
    await flushPromises()
    await deck.fly(DRONES.min, true)
    await deck.fly(DRONES.min, false)
    deck.shape(SHAPED)
    await flushPromises()
    expect(asked).toHaveBeenCalledTimes(5)
    expect([deck.fire.value, deck.plume.value]).toEqual([true, SHAPED])
  })
})

describe('a refused shape the deck forgets', () => {
  it('is asked for again, as at a new drag or key press', async () => {
    const asked = watching()
    const { deck } = await mounted('/flight')
    asked.mockResolvedValueOnce(refusal())
    deck.shape(SHAPED)
    await flushPromises()
    deck.forget()
    deck.shape({ ...SHAPED })
    await flushPromises()
    expect(asked).toHaveBeenCalledTimes(3)
    expect([deck.fire.value, deck.plume.value]).toEqual([true, SHAPED])
  })
})

describe('a shape refused after its drag moved on', () => {
  it('puts the plume back as it was before the drag', async () => {
    const asked = watching()
    const { deck } = await mounted('/flight')
    const answer = Promise.withResolvers<Response>()
    asked.mockReturnValueOnce(answer.promise)
    deck.shape(SHAPED)
    deck.shape(UPRIGHT)
    answer.resolve(refusal())
    await flushPromises()
    expect(asked).toHaveBeenCalledTimes(2)
    expect([deck.fire.value, deck.plume.value]).toEqual([false, PLUME])
  })
})

describe('a size `thermur watch` refuses over a set fire', () => {
  it.each([
    { burning: false, given: 'in clear air' },
    { burning: true, given: 'to a set fire' }
  ])('leaves the plume in the shape given $given', async ({ burning }) => {
    const asked = watching()
    const { deck } = await mounted('/flight')
    await deck.fly(DRONES.min, burning)
    deck.shape(SHAPED)
    await flushPromises()
    asked.mockResolvedValueOnce(refusal())
    await deck.fly(DRONES.value)
    expect([deck.fire.value, deck.size.value, deck.plume.value]).toEqual([true, DRONES.min, SHAPED])
  })

  it('leaves the shape the plume stood in free to set a fire once that fire is put out', async () => {
    const asked = watching()
    const { deck } = await mounted('/flight')
    await deck.fly(DRONES.min, true)
    deck.shape(SHAPED)
    asked.mockResolvedValueOnce(refusal())
    await deck.fly(DRONES.value)
    deck.shape(UPRIGHT)
    await deck.fly(DRONES.min, false)
    const before = asked.mock.calls.length
    deck.shape(SHAPED)
    await flushPromises()
    expect([before, asked.mock.calls.length]).toEqual([4, 5])
    expect([deck.fire.value, deck.plume.value]).toEqual([true, SHAPED])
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

  it('draws the ring about their drone at once as they are shown', async () => {
    const { deck, stand } = await mounted()
    const bare = rings(stand)
    deck.trace(true)
    expect(rings(stand) - bare).toBe(1)
  })

  it('keeps them hidden over a flight `thermur watch` serves, which names none', async () => {
    watching()
    const { deck } = await mounted('/flight')
    deck.trace(true)
    expect([deck.ranked.value, deck.marked.value]).toEqual([false, false])
  })
})
