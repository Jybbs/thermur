import { flushPromises } from '@vue/test-utils'
import { type Mock, vi } from 'vitest'

import { Deck } from '../../../docs/.vitepress/lib/lookout/deck.ts'
import { DRONES } from '../../../docs/.vitepress/lib/lookout/flocks.ts'
import model from '../../../docs/.vitepress/lib/rendered/composite.json' with { type: 'json' }
import { type Browser, box, browser } from './browser.ts'
import { served } from './lookout.ts'

/**
 * The frames between a reading and the third after it, each one step of the
 * flight long, a reading falling on every thirteenth.
 */
export const FRAMES = 27

/**
 * One step of the plan's flight, in seconds.
 */
export const STEP_S = model.plan.step_s

/**
 * A plume taller and narrower than the one a fire opens in, leaning west.
 */
export const SHAPED = { breadth_m: 250, height_m: 900, lean_deg: -12 }

/**
 * The same plume standing straight over the hearth.
 */
export const UPRIGHT = { ...SHAPED, lean_deg: 0 }

/**
 * Builds a deck of the fewest drones over the stand-in browser, not yet
 * drawing.
 */
export function decked(): { deck: Deck; stand: Browser } {
  const stand = browser()
  const deck = new Deck()
  deck.size.value = DRONES.min
  return { deck, stand }
}

/**
 * Mounts a deck of the fewest drones once its first flight is in place, its
 * frames running, flown in the page or served by `thermur watch` at `flight`.
 */
export async function mounted(flight?: string): Promise<{ deck: Deck; stand: Browser }> {
  if (flight !== undefined) window.history.replaceState(null, '', `/methods/lookout?flight=${flight}`)
  const { deck, stand } = decked()
  deck.mount(box('lookout-stage'))
  await flushPromises()
  stand.see(true)
  return { deck, stand }
}

/**
 * Mounts a deck of the fewest drones served by `thermur watch`, the fire it
 * opens on put out and its flight through clear air in place.
 */
export async function cleared(): Promise<{ deck: Deck; stand: Browser }> {
  const { deck, stand } = await mounted('/flight')
  await deck.fly(DRONES.min, false)
  return { deck, stand }
}

/**
 * Stands in for `thermur watch`, answering every request with a flight of the
 * fewest drones and recording each address asked.
 */
export function watching(): Mock<(address: string) => Promise<Response>> {
  const asked = vi.fn<(address: string) => Promise<Response>>(() => Promise.resolve(served(DRONES.min)))
  vi.stubGlobal('fetch', asked)
  return asked
}
