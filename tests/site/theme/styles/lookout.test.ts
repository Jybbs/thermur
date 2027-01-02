import { describe, expect, it } from 'vitest'

import bench from '../../../../docs/.vitepress/theme/styles/lookout-bench.css?raw'
import plane from '../../../../docs/.vitepress/theme/styles/lookout.css?raw'
import { declared, styled } from '../../common/sheets.ts'

/**
 * The condition a rule that moves stands under, and what its selector opens
 * on while the page's pause is off.
 */
const GUARDS = { motion: '(prefers-reduced-motion: no-preference)', pause: ":root:not([data-paused='true'])" } as const

/**
 * Lists each rule of the stylesheet whose text is `sheet` that animates or
 * eases a change, as its selector, the condition it stands under, and whether
 * its selector opens on the pause's guard.
 */
const moving = (sheet: string): { condition: string | undefined; held: boolean; selector: string }[] =>
  styled(sheet)
    .filter(rule => /\b(?:animation|scale|transition)[\w-]*\s*:/u.test(rule.cssText))
    .map(rule => ({
      condition: (rule.parentRule as CSSMediaRule | null)?.conditionText,
      held: rule.selectorText.startsWith(GUARDS.pause),
      selector: rule.selectorText
    }))

describe('the Lookout’s motion', () => {
  it('pulses the ring about the diamond', () => {
    expect(moving(plane).map(({ selector }) => selector)).toEqual([`${GUARDS.pause} .lookout-pin::before`])
  })

  it.for([...moving(plane), ...moving(bench)])(
    'moves $selector only for a reader who has not asked for reduced motion',
    ({ condition }) => {
      expect(condition).toBe(GUARDS.motion)
    }
  )

  it.for([...moving(plane), ...moving(bench)])('holds $selector still while the page’s pause is on', ({ held }) => {
    expect(held).toBe(true)
  })
})

describe('the Lookout’s plane under a drag', () => {
  it('keeps a touch on the diamond from scrolling the page', () => {
    expect(declared('touch-action', '.lookout-pin', plane)).toBe('none')
  })

  it('selects none of its text', () => {
    expect(declared('user-select', '.lookout-field', plane)).toBe('none')
  })
})

describe('the bench’s sliders', () => {
  it('draw a track 8 pixels high under a thumb 16 pixels across, as a browser draws its own range input', () => {
    expect(declared('height', '.lookout-shaper .kit-slider-track', bench)).toBe('8px')
    expect(declared('height', '.lookout-shaper .kit-slider-thumb', bench)).toBe('16px')
    expect(declared('width', '.lookout-shaper .kit-slider-thumb', bench)).toBe('16px')
  })
})
