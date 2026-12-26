import type { VueWrapper } from '@vue/test-utils'

import type { Readout } from '../../../docs/.vitepress/lib/lookout/drawing.ts'

/**
 * Presses the fire button.
 */
export const fired = (widget: VueWrapper): Promise<void> => widget.get('.lookout-fire').trigger('click')

/**
 * Builds the boxes a Lookout reads into, each an element of its own.
 */
export const readouts = (): Readout => ({
  drones: document.createElement('span'),
  groups: document.createElement('span'),
  polarization: document.createElement('span'),
  time: document.createElement('span')
})

/**
 * Answers as `thermur watch` does where it refuses a flight.
 */
export const refusal = (): Response => new Response(null, { status: 400 })

/**
 * Answers as `thermur watch` does with a flight of `count` drones two frames
 * long.
 */
export const served = (count: number): Response =>
  Response.json({
    drones: count,
    frame_s: 0.5,
    roost_m: [1000, 1000],
    spacing_m: 15,
    positions: Array.from({ length: count * 6 }, (_, at) => at),
    velocities: Array.from({ length: count * 6 }, () => 1)
  })
