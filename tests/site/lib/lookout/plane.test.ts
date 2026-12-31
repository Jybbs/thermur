// @vitest-environment happy-dom
import { describe, expect, it } from 'vitest'

import { Tones } from '../../../../docs/.vitepress/lib/canvas/tones.ts'
import { DRONES } from '../../../../docs/.vitepress/lib/lookout/flocks.ts'
import { Plane } from '../../../../docs/.vitepress/lib/lookout/plane.ts'
import model from '../../../../docs/.vitepress/lib/rendered/composite.json' with { type: 'json' }
import { type Browser, browser } from '../../common/browser.ts'

/**
 * Paints the plane of a drawing `h` by `w` on a stand-in browser, returning
 * every text it wrote.
 */
function written(h: number, w: number): string[] {
  const stand = browser()
  new Plane(h, w).paint(document.createElement('canvas').getContext('2d')!, 'light', new Tones())
  return (stand.context['fillText']?.mock.calls ?? []).map(([text]) => String(text))
}

/**
 * Draws the guide of a plane `h` by `w` to a crest 700 pixels across and 300
 * down at `strength` on a stand-in browser, returning the stand-ins.
 */
function guided(h: number, w: number, strength: number): Browser {
  const stand = browser()
  new Plane(h, w).guide(stand.pen, 'light', strength, 700, 300)
  return stand
}

describe('Plane', () => {
  it.each([
    { count: DRONES.start, drawn: 7, h: 682, w: 1100 },
    { count: DRONES.min, drawn: 7, h: 682, w: 1100 },
    { count: DRONES.start, drawn: 5.2, h: 520, w: 836 },
    { count: DRONES.start, drawn: 3, h: 682, w: 440 },
    { count: DRONES.start * 8, drawn: 3.5, h: 682, w: 1100 },
    { count: DRONES.value, drawn: 3.5, h: 520, w: 836 }
  ])('draws the launch spacing $drawn pixels long for $count drones, $w by $h', ({ count, drawn, h, w }) => {
    const plane = new Plane(h, w, count)
    expect([plane.ox, plane.oy]).toEqual([w / 2, h - 24])
    expect(plane.scale).toBeCloseTo(drawn / model.plan.spacing_m, 12)
  })

  it.each([
    { h: 520, left: 26, top: 22, w: 836 },
    { h: 300, left: 18, top: 16.5, w: 400 }
  ])('keeps a sky $left pixels in from each side and $top down, $w by $h', ({ h, left, top, w }) => {
    const plane = new Plane(h, w)
    const sky = [left, w - left, top].map(at => expect.closeTo(at, 9) as unknown)
    expect([plane.left, plane.right, plane.top]).toEqual(sky)
  })

  it('names the hearth and the axes and marks the meters east, west, and up', () => {
    expect(written(682, 1100)).toEqual(
      expect.arrayContaining(['0,0 HEARTH', 'WIDTH / LEAN +X', '+Y HEIGHT', '−200m', '+200m', '+400m'])
    )
  })

  it('leaves off the meters that would crowd the hearth’s name', () => {
    const texts = written(682, 600)
    expect(texts).toContain('−400m')
    expect(texts).not.toContain('−200m')
  })

  it('spaces its grid wider where the meters draw close together', () => {
    const texts = written(292, 358)
    expect(texts).toContain('+500m')
    expect(texts).not.toContain('+200m')
  })

  it('paints nothing in a drawing with no room', () => {
    expect(written(0, 0)).toEqual([])
  })
})

describe('Plane’s guide', () => {
  it('runs dashed from a crest down to the ground line and across to the hearth’s vertical, a dot where each lands', () => {
    const stand = guided(682, 1100, 1)
    expect(stand.context['moveTo']!.mock.calls[0]).toEqual([700, 658])
    expect(stand.context['lineTo']!.mock.calls).toEqual([
      [700, 300],
      [550, 300]
    ])
    expect(stand.context['setLineDash']!.mock.calls).toEqual([[[3, 4]], [[]]])
    expect(stand.context['arc']!.mock.calls).toEqual([
      [700, 658, 2.5, 0, Math.PI * 2],
      [550, 300, 2.5, 0, Math.PI * 2]
    ])
  })

  it('fades its lines and its dots with the flame’s strength', () => {
    expect(guided(682, 1100, 0.5).wrote('globalAlpha')).toEqual([0.21, 0.45])
  })

  it.each([
    { h: 682, strength: 0, w: 1100, why: 'at no strength' },
    { h: 0, strength: 1, w: 0, why: 'in a drawing with no room' }
  ])('draws nothing $why', ({ h, strength, w }) => {
    expect(guided(h, w, strength).context['lineTo']).toBeUndefined()
  })
})
