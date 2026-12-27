// @vitest-environment happy-dom
import type { VueWrapper } from '@vue/test-utils'
import { afterEach, describe, expect, it, vi } from 'vitest'

const SWEPT = '../../../docs/.vitepress/lib/measured/still-air.json'

/**
 * Mounts the still-air widget over the measured sweep with every slope and the
 * rank correlation left out, as a sweep defining neither writes them, at the
 * widths `mountAt` takes.
 */
const unfitted = async (column: number, host: number): Promise<VueWrapper> => {
  const swept = (await import(SWEPT, { with: { type: 'json' } })).default
  vi.doMock(SWEPT, () => ({ default: { ...swept, slopes: {}, speed_by_size: null } }))
  const { mountAt } = await import('../common/still-air.ts')
  return mountAt(column, host)
}

afterEach(() => {
  document.body.innerHTML = ''
  vi.doUnmock(SWEPT)
  vi.resetModules()
})

describe('ResultsScaling over a sweep defining no fit', () => {
  it('reads each slope and the rank correlation the sweep left out as a dash', async () => {
    const wrapper = await unfitted(624, 594)
    const notes = wrapper.findAll('.sb-mini-note').map(note => note.text())

    expect(wrapper.find('.sb-dock-top').text()).toContain('β —')
    expect(wrapper.find('.sb-stage svg').text()).toContain('β —')
    expect(notes).toEqual(['ρ — (starlings −0.13)', 'share in the largest radio group · β —'])
  })

  it('reads the active pillar’s slope as a dash once vertical', async () => {
    const wrapper = await unfitted(390, 360)

    expect(wrapper.find('.sb-m-slope').text()).toBe('β —')
  })
})
