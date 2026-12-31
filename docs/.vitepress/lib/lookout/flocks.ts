import * as common from '../common.ts'
import source from '../rendered/composite.json' with { type: 'json' }
import type { Playing, Watched } from './flight.ts'
import { Flying } from './flying.ts'
import { Replayed } from './replayed.ts'

/**
 * The flock sizes the Lookout's slider sets: from a few tens of drones to
 * 5,000, the largest flock the radio's table was checked at against an exact
 * search of every pair, by tens, the flock the Lookout opens on, the stops an
 * arrow key steps between, and the plan's default.
 */
export const DRONES = {
  max: 5000,
  min: 20,
  start: 300,
  step: 10,
  stops: [20, 50, 100, 200, 500, 1000, 2000, 5000],
  value: source.plan.drones
} as const

/**
 * Builds the flight of `count` drones the Lookout plays, flown in the page from
 * the plan's seed where `served` is `null`, and otherwise the flight `thermur
 * watch` flies through the package's graph at the address `served`, rejecting
 * where that address answers with an error. A set `fire` adds `fire=1` to the
 * request, and the flight is the same with it or without, in the page and under
 * `thermur watch` alike, since the composite reads no heat from the air. A
 * canceled `signal` stops the transfer and discards a late answer before
 * decoding or replaying it.
 */
export async function played(
  count: number,
  served: string | null,
  fire = false,
  signal?: AbortSignal
): Promise<Playing> {
  if (!Number.isInteger(count) || count < DRONES.min || count > DRONES.max) {
    throw new RangeError(`Expected a flock of ${DRONES.min} to ${DRONES.max} drones`)
  }
  signal?.throwIfAborted()
  if (served === null) return new Flying(count, source.plan.seed)
  const asked = new URLSearchParams({ drones: String(count), ...(fire && { fire: '1' }) })
  const answer = await fetch(`${served}?${asked}`, { signal })
  signal?.throwIfAborted()
  if (!answer.ok) throw new Error(`${served} answered ${answer.status} for ${count} drones`)
  const frames = (await answer.json()) as Watched
  signal?.throwIfAborted()
  return new Replayed(frames)
}

/**
 * Finds where a flock of `count` drones sits along the rail's log scale.
 */
export const railed = (count: number): number => Math.log10(count)

/**
 * Finds the flock size nearest the place `at` on the rail, by the slider's
 * step and within its bounds.
 */
export const sized = (at: number): number =>
  common.clamp(Math.round(10 ** at / DRONES.step) * DRONES.step, DRONES.min, DRONES.max)

/**
 * Reads the flock's size aloud, naming the plan's default where it stands
 * there.
 */
export const spoken = (count: number): string =>
  `${count.toLocaleString('en-US')} drones${count === DRONES.value ? ', the default' : ''}`
