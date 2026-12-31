import { describe, expect, it } from 'vitest'

import { FLIGHT } from '../../../../docs/.vitepress/lib/front/flock.ts'
import { Flown } from '../../../../docs/.vitepress/lib/front/flown.ts'
import { Flying } from '../../../../docs/.vitepress/lib/lookout/flying.ts'
import model from '../../../../docs/.vitepress/lib/rendered/composite.json' with { type: 'json' }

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
