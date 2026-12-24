import { describe, expect, it } from 'vitest'

import sheet from '../../../../docs/.vitepress/theme/styles/still-air.css?raw'
import { computed, declared, styled } from '../../common/sheets.ts'

/**
 * A dock card's gauge, its bar inside its track.
 */
const GAUGE = '<span class="sb-db-bar-track"><span class="sb-db-bar-fill" style="width:50%"></span></span>'

/**
 * Reads the grid columns the widget's sheet declares for `selector` inside its
 * query for a widget wide enough to lie flat.
 */
function wide(selector: string): string {
  return styled(sheet)
    .find(
      rule =>
        (rule.parentRule as CSSContainerRule | null)?.conditionText === '(width >= 620px)' &&
        rule.selectorText === selector
    )!
    .style.getPropertyValue('grid-template-columns')
}

describe('a dock card’s gauge', () => {
  it('sets its bar as a block, since an inline span takes neither width nor height', () => {
    expect(computed(GAUGE, 'display', '.sb-db-bar-fill', sheet)).toBe('block')
  })
})

describe('the widget’s own width', () => {
  it('is what its queries measure', () => {
    expect(declared('container-type', '.sb-shell', sheet)).toBe('inline-size')
  })

  it.each([
    { flat: 'repeat(3, minmax(0, 1fr))', selector: '.sb-dock-grid', upright: 'repeat(2, minmax(0, 1fr))' },
    { flat: 'repeat(2, minmax(0, 1fr))', selector: '.sb-unnormed', upright: 'minmax(0, 1fr)' }
  ])('widens the grid of $selector from 620 px', ({ flat, selector, upright }) => {
    expect(declared('grid-template-columns', selector, sheet)).toBe(upright)
    expect(wide(selector)).toBe(flat)
  })
})
