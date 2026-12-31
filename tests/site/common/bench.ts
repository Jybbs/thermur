import { Slider } from '@thermur/kit'
import { type DOMWrapper, type VueWrapper, flushPromises } from '@vue/test-utils'
import { vi } from 'vitest'

import { type Column, type Plume, PLUME, shaped } from '../../../docs/.vitepress/lib/lookout/crest.ts'
import { DRONES, railed } from '../../../docs/.vitepress/lib/lookout/flocks.ts'
import { Plane } from '../../../docs/.vitepress/lib/lookout/plane.ts'
import LookoutFlight from '../../../docs/.vitepress/theme/lookout.ts'
import type { Browser } from './browser.ts'
import { served } from './lookout.ts'
import { charted } from './rules.ts'

/**
 * The address the page opens on where `thermur watch` serves its flights.
 */
const OPENED = '/methods/lookout?flight=/flight'
/**
 * The name of the slider setting the flock's size.
 */
const RAIL = 'Drones in the flock'

/**
 * The view the Lookout draws the flock it opens on in on the stand-in
 * browser's canvas, 1,200 pixels across and 800 down.
 */
export const VIEW = new Plane(800, 1200)

/**
 * Stands `plume` on `VIEW`, as the Lookout draws and reads it there.
 */
export const stood = (plume: Plume): Column => shaped(plume, VIEW)

/**
 * The plume a fire opens in as it stands on `VIEW`.
 */
export const OPEN = stood(PLUME)

/**
 * Reads the flock's size the rail shows.
 */
export const counted = (widget: VueWrapper): string => widget.get('.lookout-count').text()

/**
 * Reads how each gauge matching `selector` names itself to assistive
 * technology.
 */
export const gauged = (widget: VueWrapper, selector: string): Record<string, string | undefined>[] =>
  widget.findAll(selector).map(gauge => ({ label: gauge.attributes('aria-label'), role: gauge.attributes('role') }))

/**
 * Finds the key of the bench named `name`.
 */
export const key = (widget: VueWrapper, name: string): DOMWrapper<HTMLButtonElement> =>
  widget.findAll<HTMLButtonElement>('.lookout-key').find(each => each.text() === name)!

/**
 * Presses the capsule that sets the fire, which puts out a set one, and waits
 * for the flight it flies.
 */
export async function fired(widget: VueWrapper): Promise<void> {
  await widget.get('.lookout-fire').trigger('click')
  await flushPromises()
}

/**
 * Reads whether the capsule shows the fire as set.
 */
export const lit = (widget: VueWrapper): boolean => widget.get('.lookout-fire').attributes('aria-pressed') === 'true'

/**
 * Mounts the Lookout 672 pixels across, its frames running, once its first
 * flight is in place.
 */
export async function mounted(reduced = false): Promise<{ stand: Browser; widget: VueWrapper }> {
  const { stand, widget } = charted(LookoutFlight, 672, reduced)
  await flushPromises()
  stand.see(true)
  stand.frames.run(2, 50)
  await flushPromises()
  return { stand, widget }
}

/**
 * Moves the rail to `count` drones without letting go.
 */
export const railing = (widget: VueWrapper, count: number): void => {
  slider(widget, RAIL).vm.$emit('change', railed(count))
}

/**
 * Lets go of the rail at `count` drones, the fewest it sets unless given, and
 * waits for the flight it flies.
 */
export async function resized(widget: VueWrapper, count: number = DRONES.min): Promise<void> {
  slider(widget, RAIL).vm.$emit('commit', railed(count))
  await flushPromises()
}

/**
 * Finds the slider named `label`.
 */
export const slider = (widget: VueWrapper, label: string): VueWrapper =>
  widget.findAllComponents(Slider).find(each => each.props('label') === label)! as VueWrapper

/**
 * Reads the size the rail's thumb speaks.
 */
export const spoken = (widget: VueWrapper): string | undefined =>
  widget.get('.lookout-rail [role=slider]').attributes('aria-valuetext')

/**
 * Mounts the Lookout where `thermur watch` has yet to answer for its first
 * flight.
 */
export function waiting(): VueWrapper {
  window.history.replaceState(null, '', OPENED)
  vi.stubGlobal('fetch', () => Promise.withResolvers<Response>().promise)
  return charted(LookoutFlight, 672).widget
}

/**
 * Mounts the Lookout over the flock it opens on as `thermur watch` serves it,
 * once its first flight is in place, beside every address it asks.
 */
export async function watched(): Promise<{ asked: string[]; widget: VueWrapper }> {
  window.history.replaceState(null, '', OPENED)
  const asked: string[] = []
  vi.stubGlobal('fetch', (address: string) => {
    asked.push(address)
    return Promise.resolve(served(DRONES.start))
  })
  const { widget } = charted(LookoutFlight, 672)
  await flushPromises()
  return { asked, widget }
}

/**
 * Reads the seconds the bench shows the flight has flown, a dash before a
 * flight is in place.
 */
export const timed = (widget: VueWrapper): string =>
  /Time (?<seconds>\S+) s/u.exec(widget.get('.lookout-response .lookout-value').text())!.groups!['seconds']!
