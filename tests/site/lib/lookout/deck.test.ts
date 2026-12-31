// @vitest-environment happy-dom
import { flushPromises } from '@vue/test-utils'
import { afterEach, describe, expect, it } from 'vitest'
import { watch } from 'vue'

import { PLUME, shaped } from '../../../../docs/.vitepress/lib/lookout/crest.ts'
import { Deck } from '../../../../docs/.vitepress/lib/lookout/deck.ts'
import { OPENING } from '../../../../docs/.vitepress/lib/lookout/flight.ts'
import { DRONES } from '../../../../docs/.vitepress/lib/lookout/flocks.ts'
import { RELEASED, box } from '../../common/browser.ts'
import { FRAMES, SHAPED, STEP_S, UPRIGHT, cleared, decked, mounted, watching } from '../../common/deck.ts'
import { licks, refusal, rings, served } from '../../common/lookout.ts'

afterEach(() => {
  window.history.replaceState(null, '', '/')
})

describe('Deck', () => {
  it('opens over a set fire at twice the flight’s speed, its updraft arrows shown and its neighbor lines hidden', () => {
    const deck = new Deck()
    expect({
      drafts: deck.drafts.value,
      fire: deck.fire.value,
      marked: deck.marked.value,
      pace: deck.pace.value,
      plume: deck.plume.value,
      size: deck.size.value
    }).toEqual({ drafts: true, fire: true, marked: false, pace: 2, plume: PLUME, size: DRONES.start })
  })

  it('hands on each reading of the flight, written over one record', async () => {
    const { deck, stand } = await mounted()
    const seen: number[] = []
    watch(deck.reading, reading => seen.push(reading!.seconds), { flush: 'sync' })
    stand.frames.run(FRAMES, STEP_S * 1000)
    expect(seen).toHaveLength(3)
    expect(seen.at(-1)).toBeCloseTo(OPENING + FRAMES * STEP_S * deck.pace.value, 9)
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
    stand.frames.run(FRAMES, STEP_S * 1000)
    expect(deck.reading.value!.seconds).toBeCloseTo(OPENING + FRAMES * STEP_S * pace, 9)
  })

  it('plays the first flight at a speed set before it arrives', async () => {
    const { deck, stand } = decked()
    deck.mount(box('lookout-stage'))
    deck.quicken(2)
    await flushPromises()
    stand.see(true)
    stand.frames.run(FRAMES, STEP_S * 1000)
    expect(deck.reading.value!.seconds).toBeCloseTo(OPENING + FRAMES * STEP_S * 2, 9)
  })
})

describe('Deck’s plume', () => {
  it('sets the fire by flying the flock again where a shape is given to a plume not yet set', async () => {
    const asked = watching()
    const { deck } = await cleared()
    deck.shape(SHAPED)
    await flushPromises()
    expect(asked.mock.calls.map(([address]) => address)).toEqual([
      `/flight?drones=${DRONES.min}&fire=1`,
      `/flight?drones=${DRONES.min}`,
      `/flight?drones=${DRONES.min}&fire=1`
    ])
    expect([deck.fire.value, deck.plume.value]).toEqual([true, SHAPED])
  })

  it('shapes the plume of a set fire with the flight left playing', async () => {
    const asked = watching()
    const { deck, stand } = await mounted('/flight')
    await deck.fly(DRONES.min, true)
    stand.frames.run(FRAMES, STEP_S * 1000)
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
    stand.frames.run(FRAMES, STEP_S * 1000)
    deck.shape(SHAPED)
    const { x, y } = shaped(SHAPED, deck.reading.value!.view)
    expect(stand.context['lineTo']!.mock.calls).toContainEqual([x, y])
  })
})

describe('Deck’s standing plume', () => {
  it('reads the plume standing on the plane its flight is drawn on, once a reading names it', async () => {
    const { deck } = decked()
    const before = deck.standing
    deck.mount(box('lookout-stage'))
    await flushPromises()
    expect([before, deck.standing]).toEqual([undefined, shaped(PLUME, deck.reading.value!.view)])
  })

  it('reads a taller plume under the same diamond once a larger flock plays', async () => {
    const { deck } = await mounted()
    const few = deck.standing!
    await deck.fly(DRONES.value)
    expect(deck.standing).toMatchObject({ x: few.x, y: few.y })
    expect(deck.standing!.height_m).toBeGreaterThan(few.height_m)
  })
})

describe('Deck’s flame', () => {
  it('lights only once the flight flown through the fire arrives, whatever is set meanwhile', async () => {
    const asked = watching()
    const { deck, stand } = await cleared()
    stand.frames.run(FRAMES, STEP_S * 1000)
    const dark = licks(stand)
    const answer = Promise.withResolvers<Response>()
    asked.mockReturnValueOnce(answer.promise)
    void deck.fly(DRONES.min, true)
    deck.quicken(4)
    stand.frames.run(FRAMES, STEP_S * 1000)
    const early = licks(stand) - dark
    answer.resolve(served(DRONES.min))
    await flushPromises()
    stand.frames.run(FRAMES, STEP_S * 1000)
    expect([early, licks(stand) > dark]).toEqual([0, true])
  })
})

describe('Deck’s updraft arrows', () => {
  it('hides and shows them', async () => {
    const { deck } = await mounted()
    const shown = [false, true].map(drafts => {
      deck.waft(drafts)
      return deck.drafts.value
    })
    expect(shown).toEqual([false, true])
  })
})

describe('a shape `thermur watch` refuses', () => {
  it('puts the plume, the size, and the fire back as they were', async () => {
    const asked = watching()
    const { deck } = await cleared()
    asked.mockResolvedValueOnce(refusal())
    deck.shape(SHAPED)
    const moved = deck.plume.value
    await flushPromises()
    expect([moved, deck.plume.value, deck.size.value, deck.fire.value]).toEqual([SHAPED, PLUME, DRONES.min, false])
  })

  it.each([
    { flights: 3, plume: { ...SHAPED }, rest: 'the shape refused' },
    { flights: 4, plume: UPRIGHT, rest: 'another shape' }
  ])('has asked for $flights flights once a drag rests on $rest', async ({ flights, plume }) => {
    const asked = watching()
    const { deck } = await cleared()
    asked.mockResolvedValueOnce(refusal())
    deck.shape(SHAPED)
    await flushPromises()
    deck.shape(plume)
    await flushPromises()
    expect(asked).toHaveBeenCalledTimes(flights)
  })

  it('is asked for again once a fire has been set and put out', async () => {
    const asked = watching()
    const { deck } = await cleared()
    asked.mockResolvedValueOnce(refusal())
    deck.shape(SHAPED)
    await flushPromises()
    await deck.fly(DRONES.min, true)
    await deck.fly(DRONES.min, false)
    deck.shape(SHAPED)
    await flushPromises()
    expect(asked).toHaveBeenCalledTimes(6)
    expect([deck.fire.value, deck.plume.value]).toEqual([true, SHAPED])
  })
})

describe('a refused shape the deck forgets', () => {
  it('is asked for again, as at a new drag or key press', async () => {
    const asked = watching()
    const { deck } = await cleared()
    asked.mockResolvedValueOnce(refusal())
    deck.shape(SHAPED)
    await flushPromises()
    deck.forget()
    deck.shape({ ...SHAPED })
    await flushPromises()
    expect(asked).toHaveBeenCalledTimes(4)
    expect([deck.fire.value, deck.plume.value]).toEqual([true, SHAPED])
  })
})

describe('a shape refused after its drag moved on', () => {
  it('puts the plume back as it was before the drag', async () => {
    const asked = watching()
    const { deck } = await cleared()
    const answer = Promise.withResolvers<Response>()
    asked.mockReturnValueOnce(answer.promise)
    deck.shape(SHAPED)
    deck.shape(UPRIGHT)
    answer.resolve(refusal())
    await flushPromises()
    expect(asked).toHaveBeenCalledTimes(3)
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
