import { describe, expect, it, vi } from 'vitest'

import * as common from '../../../../docs/.vitepress/lib/common.ts'
import { FLIGHT } from '../../../../docs/.vitepress/lib/front/flock.ts'
import { Flown } from '../../../../docs/.vitepress/lib/front/flown.ts'
import { cresting } from '../../../../docs/.vitepress/lib/front/slots.ts'
import { OPENING } from '../../../../docs/.vitepress/lib/lookout/flight.ts'
import { Flying, SLICE } from '../../../../docs/.vitepress/lib/lookout/flying.ts'
import model from '../../../../docs/.vitepress/lib/rendered/composite.json' with { type: 'json' }

/**
 * The steps a flight is flown where each of its frames is compared.
 */
const STEPS = 40

/**
 * Ranks the other drones of `positions` within the radio's range of the first
 * by their distance from it, nearest first, the plan's `neighbors` of them and
 * `-1` past the last.
 */
function nearest(positions: ArrayLike<number>): number[] {
  const best = new Float64Array(model.plan.neighbors).fill(Infinity)
  const into = new Int32Array(model.plan.neighbors).fill(-1)
  for (let other = 1; other < positions.length / 3; other++) {
    const distance = common.apart(other * 3, positions, positions, 0)
    if (distance <= model.radio.range_m) common.ranked(best, distance, into, other)
  }
  return [...into]
}

/**
 * Finds the mean height the drones of `flying` fly at, in meters.
 */
function height(flying: Flying): number {
  let sum = 0
  for (let at = 2; at < flying.positions.length; at += 3) sum += flying.positions[at]!
  return sum / flying.count
}

describe('Flying', () => {
  it('flies the package composite from the seed it is given under no push', () => {
    const flying = new Flying(40, 2)
    const flown = new Flown(40, 2)
    flown.launch()
    for (let step = 0; step < 10; step++) {
      flying.play(model.plan.step_s + 1e-9)
      flown.advance(new Float64Array(120))
    }
    expect(flying.count).toBe(40)
    expect(flying.reach).toBe(3 * model.plan.spacing_m)
    expect([...flying.positions]).toEqual([...flown.composite.positions])
    expect(flying.seconds).toBeCloseTo(flown.seconds, 9)
  })

  it('moves on by whole steps, carrying what is left to the next frame', () => {
    const flying = new Flying(40, 2)
    flying.play(model.plan.step_s / 2)
    expect(flying.seconds).toBe(0)
    flying.play(model.plan.step_s / 2 + 1e-9)
    expect(flying.seconds).toBeCloseTo(model.plan.step_s, 9)
  })

  it('names the senders its first drone ranks, one place for each neighbor the plan sets', () => {
    const flying = new Flying(40, 2)
    flying.play(model.plan.step_s + 1e-9)
    expect(flying.ranks).toHaveLength(model.plan.neighbors)
    expect([...flying.ranks].filter(sender => sender >= 0)).not.toContain(0)
    expect(Math.max(...flying.ranks)).toBeLessThan(40)
  })

  it('names the senders the composite ranks for its first drone, and not the next drone’s', () => {
    const flying = new Flying(40, 2)
    const flown = new Flown(40, 2)
    flown.launch()
    flying.play(model.plan.step_s + 1e-9)
    flown.advance(new Float64Array(120))
    const { neighbors } = model.plan
    const ranked = (drone: number): number[] =>
      Array.from(flown.composite.ranks.subarray(drone * neighbors, (drone + 1) * neighbors))
    expect([...flying.ranks]).toEqual(ranked(0))
    expect([...flying.ranks]).not.toEqual(ranked(1))
  })

  it('flies no more in one frame than the site’s flocks do', () => {
    const flying = new Flying(40, 2)
    flying.play(5)
    expect(flying.seconds).toBeLessThanOrEqual(FLIGHT.stretch)
  })
})

describe('Flying’s crests', () => {
  it('reads a drone as cresting from the countdown the composite holds for it', () => {
    const flying = new Flying(40, 2)
    const flown = new Flown(40, 2)
    flown.launch()
    const drones = Array.from({ length: 40 }, (_, drone) => drone)
    const held = (drone: number): boolean => cresting(model.noise, flown.composite.forces[drone * 3]!, 0.55)
    const frames = { held: [] as boolean[][], read: [] as boolean[][] }
    for (let step = 0; step < STEPS; step++) {
      flying.play(model.plan.step_s + 1e-9)
      flown.advance(new Float64Array(120))
      frames.read.push(drones.map(drone => flying.cresting(drone)))
      frames.held.push(drones.map(drone => held(drone)))
    }
    expect(frames.read).toEqual(frames.held)
  })
})

describe('Flying as it launches', () => {
  it('names the drones nearest its first within the radio’s range as that drone’s senders, with no step flown', () => {
    const flying = new Flying(40, 2)
    expect([flying.seconds, ...flying.ranks]).toEqual([0, ...nearest(flying.positions)])
    expect(flying.ranks[0]).toBeGreaterThan(0)
  })

  it('flies every frame after as the composite does where no sender is ranked at launch', () => {
    const flying = new Flying(40, 2)
    const flown = new Flown(40, 2)
    flown.launch()
    const { positions, ranks, velocities } = flown.composite
    const unranked = [...ranks.subarray(0, model.plan.neighbors)]
    const frames = { ranked: [] as number[][], unranked: [] as number[][] }
    for (let step = 0; step < STEPS; step++) {
      flying.play(model.plan.step_s + 1e-9)
      flown.advance(new Float64Array(120))
      frames.ranked.push([flying.seconds, ...flying.positions, ...flying.velocities, ...flying.ranks])
      frames.unranked.push([flown.seconds, ...positions, ...velocities, ...ranks.subarray(0, model.plan.neighbors)])
    }
    expect(unranked).toEqual(Array.from({ length: model.plan.neighbors }, () => -1))
    expect(frames.ranked).toEqual(frames.unranked)
  })
})

describe('Flying’s roost', () => {
  it('launches a flight with no step flown as the plan launches one about the roost’s height', () => {
    const [east, north] = model.plan.center_m
    const flying = new Flying(40, 2)
    const flown = new Flown(40, 2, {
      ...model,
      plan: { ...model.plan, center_m: [east!, north!, 800] },
      roost: { ...model.roost, height_m: 800, radius_m: 900 }
    })
    flying.roost(800, 900)
    flown.launch()
    expect([flying.seconds, ...flying.positions]).toEqual([0, ...flown.composite.positions])
    for (let step = 0; step < 10; step++) {
      flying.play(model.plan.step_s + 1e-9)
      flown.advance(new Float64Array(120))
    }
    expect([...flying.positions]).toEqual([...flown.composite.positions])
    expect([...flying.ranks].filter(sender => sender >= 0)).not.toHaveLength(0)
  })

  it('leaves a flight under way where it flies', () => {
    const flying = new Flying(40, 2)
    flying.play(model.plan.step_s + 1e-9)
    const before = [...flying.positions]
    flying.roost(800, 900)
    expect([...flying.positions]).toEqual(before)
    expect(flying.seconds).toBeCloseTo(model.plan.step_s, 9)
  })

  it('draws a flight under way up to the height its roost moves to', () => {
    const [low, high] = [new Flying(40, 2), new Flying(40, 2)]
    for (const flying of [low, high]) flying.play(model.plan.step_s + 1e-9)
    high.roost(800, model.roost.radius_m)
    for (let step = 0; step < 200; step++) {
      for (const flying of [low, high]) flying.play(model.plan.step_s + 1e-9)
    }
    expect(height(high)).toBeGreaterThan(height(low))
  })
})

describe('Flying’s opening', () => {
  const steps = Math.round(OPENING / model.plan.step_s)

  it('flies the opening’s seconds under no push ahead of its first frame', async () => {
    const flying = new Flying(40, 2)
    const flown = new Flown(40, 2)
    flown.launch()
    await flying.open()
    for (let step = 0; step < steps; step++) flown.advance(new Float64Array(120))
    expect(flying.seconds).toBeCloseTo(OPENING, 9)
    expect([...flying.positions]).toEqual([...flown.composite.positions])
  })

  it.each([300, 1000])('rests between the slices a flock of %s drones flies its opening in', async count => {
    const rest = vi.fn<() => Promise<void>>(() => Promise.resolve())
    const flying = new Flying(count, 2)
    await flying.open(undefined, rest)
    expect(rest).toHaveBeenCalledTimes(Math.ceil(steps / Math.max(1, Math.floor(SLICE / count))) - 1)
    expect(flying.seconds).toBeCloseTo(OPENING, 9)
  })

  it('stops flying its opening once its request is canceled', async () => {
    const request = new AbortController()
    const flying = new Flying(1000, 2)
    const canceled = flying.open(request.signal, () => {
      request.abort()
      return Promise.resolve()
    })
    await expect(canceled).rejects.toMatchObject({ name: 'AbortError' })
    expect(flying.seconds).toBeLessThan(OPENING)
  })
})

describe('an opened Flying’s roost', () => {
  it('launches an opened flight not yet played again about a new roost, opened as before', async () => {
    const [moved, twin] = [new Flying(40, 2), new Flying(40, 2)]
    await moved.open()
    moved.roost(800, 900)
    twin.roost(800, 900)
    await twin.open()
    expect([moved.seconds, ...moved.positions]).toEqual([twin.seconds, ...twin.positions])
  })

  it('leaves an opened flight where it stands at the roost it was opened about', async () => {
    const flying = new Flying(40, 2)
    flying.roost(800, 900)
    await flying.open()
    const before = [...flying.positions]
    flying.roost(800, 900)
    expect([flying.seconds, ...flying.positions]).toEqual([flying.seconds, ...before])
    expect(flying.seconds).toBeCloseTo(OPENING, 9)
  })
})
