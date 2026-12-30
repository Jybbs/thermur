import { describe, expect, it, vi } from 'vitest'

import * as measured from '../../../../docs/.vitepress/lib/rules/measured.ts'

/**
 * A rule measured at three spacings, each with its mean and standard error.
 */
const RULE: measured.Rule = {
  color: 'var(--th-series-1)',
  label: 'Constant, the default',
  points: [
    { error: 0.02, given: 10, mean: 0.9 },
    { error: 0.04, given: 15, mean: 0.8 },
    { error: 0.06, given: 25, mean: 0.6 }
  ],
  short: 'Constant'
}

describe('a rule between its measured points', () => {
  it.for([
    { mean: 0.9, spacing: 10 },
    { mean: 0.85, spacing: 12.5 },
    { mean: 0.8, spacing: 15 },
    { mean: 0.7, spacing: 20 },
    { mean: 0.6, spacing: 25 }
  ])('reads $mean at $spacing m', ({ mean, spacing }) => {
    expect(measured.between(RULE, spacing).mean).toBeCloseTo(mean, 10)
    expect(measured.between(RULE, spacing).given).toBe(spacing)
  })

  it('holds the nearest end beyond the measured spacings', () => {
    expect(measured.between(RULE, 5)).toMatchObject({ error: 0.02, mean: 0.9 })
    expect(measured.between(RULE, 40)).toMatchObject({ error: 0.06, mean: 0.6 })
  })

  it('writes a point as its mean beside its standard error, to two places', () => {
    expect(measured.reading({ error: 0.0139, given: 10, mean: 0.9287 })).toBe('0.93 ± 0.01')
  })

  it('keeps a gap at an unmeasured spacing and on either side of it', () => {
    const rule = {
      ...RULE,
      points: [RULE.points[0]!, { error: null, given: 15, mean: null }, RULE.points[2]!]
    }
    expect(measured.reading(measured.between(rule, 15))).toBe('—')
    expect(measured.between(rule, 12)).toEqual({ error: null, given: 12, mean: null })
    expect(measured.between(rule, 20)).toEqual({ error: null, given: 20, mean: null })
    expect(measured.between(rule, 25)).toEqual(RULE.points[2])
  })

  it('keeps a missing error distinct from a measured zero and interpolates only between known errors', () => {
    const rule = {
      ...RULE,
      points: [
        { error: null, given: 10, mean: 0.9 },
        { error: 0, given: 15, mean: 0.8 }
      ]
    }
    expect(measured.reading(measured.between(rule, 10))).toBe('0.90')
    expect(measured.between(rule, 12.5).error).toBeNull()
    expect(measured.reading(measured.between(rule, 15))).toBe('0.80 ± 0.00')
  })
})

describe('the rules out of a trial', () => {
  const trial: measured.Trial = {
    given: { dense: 10, sparse: 25 },
    measured: {
      metric: { dense: { error: 0.1, mean: 0.7 }, sparse: { error: 0.2, mean: 0.5 } },
      reference: { sparse: { error: 0.01, mean: 0.94 }, dense: { error: 0.02, mean: 0.93 } }
    }
  }

  it('lists the rules in the order the names give, each colored by its place and named twice', () => {
    const names = { reference: ['Constant, the default', 'Constant'], metric: ['Metric', 'M'] } as const
    const rules = measured.rulesOf(names, trial)
    expect(rules.map(rule => [rule.label, rule.short, rule.color])).toEqual([
      ['Constant, the default', 'Constant', 'var(--th-series-1)'],
      ['Metric', 'M', 'var(--th-series-2)']
    ])
  })

  it('sorts each rule’s points by what each condition sets', () => {
    const [reference] = measured.rulesOf({ reference: ['Constant', 'Constant'] }, trial)
    expect(reference!.points).toEqual([
      { error: 0.02, given: 10, mean: 0.93 },
      { error: 0.01, given: 25, mean: 0.94 }
    ])
  })

  it.each(Object.entries(measured.TRIALS))(
    'carries every rule the page names out of the %s trial `mise measure` wrote',
    (_, written) => {
      expect(Object.keys(written.measured)).toContain('reference')
      expect(Object.keys(written.given).length).toBeGreaterThan(1)
    }
  )

  it('places the coupling by launch spacing and the heading by turn, as `mise render` wrote them', () => {
    expect(measured.TRIALS.coupling.given).toStrictEqual({ dense: 10, middle: 15, sparse: 25 })
    expect(measured.TRIALS.heading.given).toStrictEqual({ large: 90, small: 20 })
  })

  it('reads a field only from the conditions that set it', () => {
    const changes = { large: { frame_every: 5, turn_deg: 90 }, spontaneous: {} }
    expect(measured.setting(changes, 'turn_deg')).toStrictEqual({ large: 90 })
    expect(measured.setting(changes, 'spacing_m')).toStrictEqual({})
  })
})

it.for(['coupling', 'heading'] as const)(
  'keeps every stop when the run omitted the %s chart statistic',
  async (slot, { onTestFinished }) => {
    const path = '../../../../docs/.vitepress/lib/measured/trials.json'
    vi.resetModules()
    vi.doMock(path, () => ({ default: { readings: {} } }))
    onTestFinished(() => {
      vi.doUnmock(path)
      vi.resetModules()
    })
    const { TRIALS, rulesOf } = await import('../../../../docs/.vitepress/lib/rules/measured.ts')
    const [rule] = rulesOf({ reference: ['Default', 'Default'] }, TRIALS[slot])
    expect(rule?.points).toEqual(
      Object.values(measured.TRIALS[slot].given)
        .toSorted((a, b) => a - b)
        .map(given => ({ error: null, given, mean: null }))
    )
  }
)

it('keeps every turn in place when an entire condition has no readings', () => {
  const rules = measured.rulesOf(
    { reference: ['Constant', 'Constant'] },
    { given: { large: 90, small: 20 }, measured: { reference: { large: { error: null, mean: 0 } } } }
  )
  expect(rules[0]!.points).toEqual([
    { error: null, given: 20, mean: null },
    { error: null, given: 90, mean: 0 }
  ])
  expect(measured.reading(rules[0]!.points[1]!)).toBe('0.00')
})

describe('the rule drawn in the ink', () => {
  it('colors the inked rule with the ink and leaves the series places to the others', () => {
    const trial: measured.Trial = {
      given: { dense: 10 },
      measured: { metric: { dense: { error: 0.1, mean: 0.7 } }, reference: { dense: { error: 0.02, mean: 0.93 } } }
    }
    const names = { reference: ['Constant', 'Constant'], metric: ['Metric', 'M'] } as const
    expect(measured.rulesOf(names, trial, 'reference').map(rule => rule.color)).toEqual([
      'var(--vp-c-text-1)',
      'var(--th-series-1)'
    ])
  })
})
