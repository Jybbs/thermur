import type { Readout } from '../../../docs/.vitepress/lib/lookout/drawing.ts'

/**
 * Builds the boxes a Lookout reads into, each an element of its own.
 */
export const readouts = (): Readout => ({
  drones       : document.createElement('span'),
  groups       : document.createElement('span'),
  polarization : document.createElement('span'),
  time         : document.createElement('span')
})
