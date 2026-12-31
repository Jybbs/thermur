// @vitest-environment happy-dom
import { describe, expect, it, vi } from 'vitest'

import * as measured from '../../../../docs/.vitepress/lib/rules/measured.ts'
import RulesSpacing from '../../../../docs/.vitepress/theme/rules/spacing.ts'
import { charted } from '../../common/rules.ts'

/**
 * Holds `mean` at both ends of the track, or no reading where it is `null`.
 */
const held = (mean: number | null): measured.Trial['measured'][string] =>
  mean === null ? {} : { dense: { error: 0, mean }, sparse: { error: 0, mean } }

/**
 * Draws the coupling chart for a default holding 0.5 beside one rule holding
 * `lower` and another holding `upper`, and reads the label of the widest gap
 * from the default, its words and where it stands, beside where the tie of the
 * rule at `row` puts it: midway along the tie and 7 px above it.
 */
function gapOver(lower: number | null, row: number, upper: number): Record<'label' | 'tie', (number | string)[]> {
  const rules = measured.rulesOf(
    { reference: ['Constant', 'Constant'], lower: ['Lower', 'Lower'], upper: ['Upper', 'Upper'] },
    { given: { dense: 10, sparse: 25 }, measured: { reference: held(0.5), lower: held(lower), upper: held(upper) } }
  )
  vi.spyOn(measured, 'rulesOf').mockReturnValueOnce(rules)
  const { host } = charted(RulesSpacing, 672)
  const label = host.querySelector('svg')!.lastElementChild!
  const reading = host.querySelectorAll('g.rules-fade')[row]!.lastElementChild!
  const tie = reading.previousElementSibling!.previousElementSibling!
  const at = (name: string): number => Number(tie.getAttribute(name))
  return {
    label: [label.textContent, Number(label.getAttribute('x')), Number(label.getAttribute('y'))],
    tie: [label.textContent, (at('x1') + at('x2')) / 2, at('y1') - 7]
  }
}

describe('the widest gap from the default', () => {
  it.for([
    { label: '+0.30', lower: 0.4, row: 2, title: 'a rule farther above the default than another is below', upper: 0.8 },
    { label: '+0.30', lower: null, row: 2, title: 'a rule above the default where no other has a reading', upper: 0.8 },
    { label: '−0.30', lower: 0.2, row: 1, title: 'a rule farther below the default than another is above', upper: 0.6 }
  ])('is labeled with its sign over the tie of $title', ({ label, lower, row, upper }) => {
    const gap = gapOver(lower, row, upper)
    expect(gap.label).toEqual(gap.tie)
    expect(gap.label[0]).toBe(label)
  })
})
