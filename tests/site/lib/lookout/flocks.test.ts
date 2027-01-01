import { afterEach, describe, expect, it, vi } from 'vitest'

import { Deck } from '../../../../docs/.vitepress/lib/lookout/deck.ts'
import { OPENING } from '../../../../docs/.vitepress/lib/lookout/flight.ts'
import { DRONES, played, railed, sized, spoken } from '../../../../docs/.vitepress/lib/lookout/flocks.ts'
import { Flying } from '../../../../docs/.vitepress/lib/lookout/flying.ts'
import { Replayed } from '../../../../docs/.vitepress/lib/lookout/replayed.ts'
import model from '../../../../docs/.vitepress/lib/rendered/composite.json' with { type: 'json' }
import page from '../../../../docs/pages/methods/lookout.md?raw'

/**
 * Stands in for `fetch` with a one-drone flight answering each address.
 */
const serving = () =>
  vi.fn<(address: string, options: RequestInit) => Promise<Response>>(() =>
    Promise.resolve(
      Response.json({
        drones: 1,
        frame_s: 0.5,
        roost_m: [0, 0],
        positions: [1, 2, 3],
        velocities: [0, 0, 0]
      })
    )
  )

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('DRONES', () => {
  it('starts on the plan’s own flock, between its bounds and on its step', () => {
    expect(DRONES.value).toBe(model.plan.drones)
    expect(DRONES.value).toBeGreaterThanOrEqual(DRONES.min)
    expect(DRONES.value).toBeLessThanOrEqual(DRONES.max)
    expect((DRONES.value - DRONES.min) % DRONES.step).toBe(0)
    expect(DRONES.stops).toEqual(DRONES.stops.toSorted((a, b) => a - b))
  })

  it('reads on the Lookout’s page as the rail holds it', () => {
    const [low, high, marked] = [DRONES.min, DRONES.max, DRONES.value].map(count => count.toLocaleString('en-US'))
    expect(page).toContain(`from ${low} drones to ${high} on a log scale`)
    expect(page).toContain(`its default of ${marked} marked beneath it`)
  })
})

describe('the Lookout’s page', () => {
  it('opens the fire and the updrafts as the deck does', () => {
    const deck = new Deck()
    expect([deck.fire.value, deck.drafts.value]).toEqual([true, true])
    expect(page).toContain('sets a fire beneath the flock, on to begin with')
    expect(page).toContain('The *Updrafts* key shows the arrows drawn up that flame, on to begin with')
    expect(page).not.toMatch(/off to begin with|\*Updrafts\* and \*Twin\* keys/u)
  })
})

describe('played', () => {
  it.each([DRONES.min - 1, DRONES.max + 1, 21.5, Number.NaN])('rejects %s before starting a flight', async count => {
    const fetched = vi.fn<typeof fetch>()
    vi.stubGlobal('fetch', fetched)
    await expect(played(count, '/flight')).rejects.toThrow(RangeError)
    await expect(played(count, null)).rejects.toThrow(RangeError)
    expect(fetched).not.toHaveBeenCalled()
  })

  it('flies the flock in the page where no flight is served', async () => {
    const flight = await played(30, null)
    expect(flight).toBeInstanceOf(Flying)
    expect(flight.count).toBe(30)
  })

  it('asks the served address for the flight of the size given and replays it', async () => {
    const fetched = serving()
    vi.stubGlobal('fetch', fetched)
    const { signal } = new AbortController()
    const flight = await played(20, '/flight', false, signal)
    expect(fetched).toHaveBeenCalledWith('/flight?drones=20', { signal })
    expect(flight).toBeInstanceOf(Replayed)
    expect(Array.from(flight.positions)).toEqual([1, 2, 3])
  })

  it('drops the frames if the flight is canceled while its answer is being read', async () => {
    const request = new AbortController()
    const answer = Response.json({})
    vi.spyOn(answer, 'json').mockImplementation(() => {
      request.abort()
      return Promise.resolve({})
    })
    vi.stubGlobal('fetch', () => Promise.resolve(answer))
    await expect(played(20, '/flight', true, request.signal)).rejects.toMatchObject({ name: 'AbortError' })
  })

  it('rejects where the served address answers with an error', async () => {
    vi.stubGlobal('fetch', () => Promise.resolve(new Response('no', { status: 400 })))
    await expect(played(20, '/flight')).rejects.toThrow('/flight answered 400 for 20 drones')
  })
})

describe('a flight flown in the page', () => {
  it('flies from the plan’s seed, whatever its size', async () => {
    const flight = await played(30, null)
    const twin = new Flying(30, model.plan.seed)
    await twin.open()
    flight.play(1)
    twin.play(1)
    expect(Array.from(flight.positions)).toEqual(Array.from(twin.positions))
  })

  it('arrives on its opening moment, about the roost given', async () => {
    const flight = await played(30, null, false, undefined, { height_m: 800, radius_m: 900 })
    const twin = new Flying(30, model.plan.seed)
    twin.roost(800, 900)
    await twin.open()
    expect(flight.seconds).toBeCloseTo(OPENING, 9)
    expect(Array.from(flight.positions)).toEqual(Array.from(twin.positions))
  })
})

describe('the fire beneath the flock', () => {
  it('asks the served address for the flock flown through the fire only where the fire is set', async () => {
    const fetched = serving()
    vi.stubGlobal('fetch', fetched)
    await played(20, '/flight', true)
    await played(20, '/flight', false)
    expect(fetched.mock.calls.map(([address]) => address)).toEqual(['/flight?drones=20&fire=1', '/flight?drones=20'])
  })

  it('flies the same flight in the page with the fire set or not', async () => {
    const clear = await played(30, null)
    const burning = await played(30, null, true)
    clear.play(1)
    burning.play(1)
    expect(Array.from(burning.positions)).toEqual(Array.from(clear.positions))
  })

  it('pairs the fire with a separate clear-air flock at the same opening time', async () => {
    const flight = await played(30, null, true)
    expect(flight.clear!.seconds).toBe(flight.seconds)
    expect(flight.clear!.positions).not.toBe(flight.positions)
    expect(flight.clear!.positions).toEqual(flight.positions)
  })
})

describe('the rail’s log scale', () => {
  it.for(DRONES.stops)('finds a flock of %s drones again from its place on the rail', count => {
    expect(sized(railed(count))).toBe(count)
  })

  it('sets each tenfold of the flock one unit along the rail', () => {
    expect(railed(1000) - railed(100)).toBeCloseTo(1, 12)
  })

  it.for([
    { at: railed(1234), size: 1230 },
    { at: railed(1236), size: 1240 },
    { at: railed(1), size: DRONES.min },
    { at: railed(90000), size: DRONES.max }
  ])('holds the place $at to the slider’s step and its bounds, at $size drones', ({ at, size }) => {
    expect(sized(at)).toBe(size)
  })
})

describe('spoken', () => {
  it.for([
    { count: 20, said: '20 drones' },
    { count: 3000, said: '3,000 drones' },
    { count: model.plan.drones, said: `${model.plan.drones.toLocaleString('en-US')} drones, the default` }
  ])('reads $count as “$said”', ({ count, said }) => {
    expect(spoken(count)).toBe(said)
  })
})
