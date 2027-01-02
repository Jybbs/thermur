import { describe, expect, it } from 'vitest'

import * as common from '../../../../docs/.vitepress/lib/common.ts'
import { cloud, launched, spaced } from '../../../../docs/.vitepress/lib/front/launch.ts'
import model from '../../../../docs/.vitepress/lib/rendered/composite.json' with { type: 'json' }
import parity from '../../../../docs/.vitepress/lib/rendered/parity.json' with { type: 'json' }

const uniform = { ...model.plan, uniform: true }

/**
 * Launches `count` drones from the plan with the draws of `seed` and reads
 * each drone's height.
 */
function heights(count: number, seed: number): number[] {
  const positions = new Float64Array(count * 3)
  launched(common.gaussian(common.mulberry(seed)), uniform, positions, new Float64Array(count * 3))
  return Array.from(positions.filter((_, index) => index % 3 === 2))
}

/**
 * Reads the mean of `values`.
 */
function mean(values: number[]): number {
  return values.reduce((sum, value) => sum + value, 0) / values.length
}

/**
 * Launches four drones from `plan` with `draws` and then zeros, and reads
 * each drone's position.
 */
function placed(draws: number[], plan: typeof uniform): number[][] {
  const next = draws.values()
  const positions = new Float64Array(12)
  launched(() => next.next().value ?? 0, plan, positions, new Float64Array(12))
  return Array.from({ length: 4 }, (_, at) => [...positions.subarray(3 * at, 3 * at + 3)])
}

describe('launched', () => {
  it.for([0, 30])('uses the Gaussian offsets and heading draws at %i degrees of scatter', scatter => {
    const plan = { ...model.plan, course_deg: 90, uniform: false, scatter_deg: scatter }
    const draws = [1, 2, 3, -1, 2, -3].values()
    const positions = new Float64Array(3)
    const velocities = new Float64Array(3)
    launched(() => draws.next().value!, plan, positions, velocities)
    const { height, scale } = cloud(plan, 1)
    expect(positions[0]).toBeCloseTo(plan.center_m[0]! - 2 * plan.axes[1]! * scale)
    expect(positions[1]).toBeCloseTo(plan.center_m[1]! + plan.axes[0]! * scale)
    expect(positions[2]).toBeCloseTo(height + 3 * plan.axes[2]! * scale)
    const angle = scatter * (Math.PI / 180)
    const heading = [-angle, 1 + 2 * angle, -3 * angle]
    const speed = plan.cruise_m_s / Math.hypot(...heading)
    heading.forEach((value, axis) => expect(velocities[axis]).toBeCloseTo(value * speed))
  })

  it('keeps a zero draw at the center of the uniform ellipsoid', () => {
    const positions = new Float64Array(3)
    launched(() => 0, uniform, positions, new Float64Array(3))
    expect([...positions]).toEqual(model.plan.center_m)
  })

  it.for([200, 2000])(
    'holds the launch spacing cubed for each of %i drones filling its uniform cloud’s ellipsoid evenly',
    count => {
      const positions = new Float64Array(count * 3)
      const even = { ...uniform, exclusion_m: 0, sparseness_m: [0.7, 0.7] }
      launched(common.gaussian(common.mulberry(7)), even, positions, new Float64Array(count * 3))
      const semiaxes = [0, 1, 2].map(axis => {
        const values = Array.from(positions.filter((_, index) => index % 3 === axis))
        const middle = mean(values)
        return Math.sqrt((5 * values.reduce((sum, value) => sum + (value - middle) ** 2, 0)) / count)
      })
      const volume = (4 * Math.PI * semiaxes[0]! * semiaxes[1]! * semiaxes[2]!) / 3
      expect(Math.cbrt(volume / count) / spaced(model.plan)).toBeCloseTo(1, 1)
    }
  )
})

describe('the uniform launch’s clear distance', () => {
  it('starts no two drones of a uniform launch nearer than the clear distance', () => {
    const count = 500
    const positions = new Float64Array(count * 3)
    const plan = { ...uniform, course_deg: 0, stretch: 1.5 }
    launched(common.gaussian(common.mulberry(3)), plan, positions, new Float64Array(count * 3))
    const drones = Array.from({ length: count }, (_, at) => positions.subarray(3 * at, 3 * at + 3))
    const gaps = drones.flatMap((drone, at) =>
      drones
        .slice(0, at)
        .map(other => Math.hypot((drone[0]! - other[0]!) / 1.5, drone[1]! - other[1]!, drone[2]! - other[2]!))
    )
    const clear = plan.similarity_per_m * plan.spacing_m * plan.exclusion_m
    expect(clear).toBeCloseTo(13.07, 2)
    expect(gaps.reduce((least, gap) => Math.min(least, gap))).toBeGreaterThanOrEqual(clear * (1 - 1e-6))
  })

  it('fills a launch short of clear candidates out with those passed over, in the order drawn', () => {
    const candidates = [1, 1, -1, -1, 1, -1, 1, -1].flatMap((end, at) => [end, 0, 0, Math.floor(at / 2) / 10, 0])
    const drawn = placed(candidates, { ...uniform, exclusion_m: 0 })
    expect(placed(candidates, uniform)).toEqual([0, 2, 1, 3].map(at => drawn[at]))
  })

  it('raises a cloud of 2000 drones by the reference cloud’s depth and leaves one of 100 at the plan’s height', () => {
    const raised = Array.from({ length: 64 }, (_, seed) => heights(2000, seed)).flat()
    const plain = Array.from({ length: 64 }, (_, seed) => heights(100, seed)).flat()
    expect(raised.every(height => height > 0)).toBe(true)
    expect(mean(raised) / cloud(model.plan, 2000).depth).toBeCloseTo(model.plan.clearance_sd, 1)
    expect(mean(plain)).toBeCloseTo(model.plan.center_m[2]!, 0)
  })
})

describe('launched parity', () => {
  it.each(Object.entries(parity.launch))(
    'launches the package’s raised %s flock from its draws, each drone it sets on the ground climbing',
    (_, { draws, plan, positions, velocities }) => {
      const launch = { positions: new Float64Array(plan.drones * 3), velocities: new Float64Array(plan.drones * 3) }
      const next = draws.values()
      launched(() => next.next().value!, { ...model.plan, ...plan }, launch.positions, launch.velocities)
      for (const [name, held] of Object.entries({ positions, velocities })) {
        held.flat().forEach((value, index) => expect(launch[name as keyof typeof launch][index]).toBeCloseTo(value, 3))
      }
      const headings = draws.length - 3 * plan.drones
      const grounded = Array.from(positions.keys()).filter(drone => positions[drone]![2] === 0)
      expect(Math.min(...grounded.map(drone => draws[headings + 3 * drone + 2]!))).toBeLessThan(0)
      expect(Math.min(...grounded.map(drone => launch.velocities[3 * drone + 2]!))).toBeGreaterThan(0)
    }
  )
})

describe('spaced', () => {
  it.each([
    [10, 24.7],
    [15, 37.06],
    [25, 61.76]
  ])('gives a reference spacing of %f m a launch spacing of %f m', (spacing, expected) => {
    expect(spaced({ ...model.plan, spacing_m: spacing })).toBeCloseTo(expected, 1)
  })
})
