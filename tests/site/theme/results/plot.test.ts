import { expect, it } from 'vitest'

import type { Coord } from '../../../../docs/.vitepress/lib/results/ribbons.ts'
import { STATISTICS } from '../../../../docs/.vitepress/lib/results/still-air.ts'
import { buildRibbons } from '../../../../docs/.vitepress/theme/results/plot.ts'

/**
 * Places a mark at its axis across and its ratio up, so a point reads back as
 * the value laid out there.
 */
const place = (axis: number, value: number): Coord => ({ x: axis, y: value })

it('sets each edge of a ribbon’s band one standard error from its mean', () => {
  const [ribbon] = buildRibbons(place, { fixedOn: false, scrollOffset: 0 }, false)
  const { error, mean } = STATISTICS[0]!.over[0]!

  expect(error).toBeGreaterThan(0)
  expect(ribbon!.uppers[0]).toEqual({ x: 0, y: mean! + error! })
  expect(ribbon!.lowers[0]).toEqual({ x: 0, y: mean! - error! })
})
