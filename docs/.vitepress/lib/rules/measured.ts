import { markup } from '@thermur/kit'

import trials from '../measured/trials.json' with { type: 'json' }
import conditions from '../rendered/trials.json' with { type: 'json' }
import { series } from './chart.ts'

/**
 * A rule's name in full and the shorter name a narrow chart sets, by the name
 * of the candidate the trial flew, the default's first.
 */
export type Names = Readonly<Record<string, readonly [string, string]>>
/**
 * One condition of a trial as a chart reads it: what the condition sets, and
 * the statistic's mean across seeds beside its standard error, where known.
 */
export interface Point {
  error: number | null
  given: number
  mean: number | null
}
/**
 * One rule as a chart draws it: its color, its name in full and short, and
 * its points in order of what each condition sets.
 */
export interface Rule {
  color: string
  label: string
  points: Point[]
  short: string
}
/**
 * What one trial measured: what each condition sets, as `mise render` writes
 * it from the trial, and each candidate's statistic by condition, as
 * `mise measure` writes it from a run.
 */
export interface Trial {
  given: Readonly<Record<string, number>>
  measured: Readonly<Record<string, Readonly<Record<string, Omit<Point, 'given'>>>>>
}

/**
 * Reads the value `field` takes under each condition that sets it, out of the
 * changes each condition makes to the plan.
 */
export const setting = (
  changes: Readonly<Record<string, Readonly<Record<string, number>>>>,
  field: string
): Record<string, number> =>
  Object.fromEntries(
    Object.entries(changes).flatMap(([condition, set]) => (field in set ? [[condition, set[field]!]] : []))
  )

/** A run that omits a chart's statistic leaves every rule in that chart unmeasured. */
const { coupling, heading } = Object.assign({ coupling: {}, heading: {} }, trials)

/**
 * The coupling trial by launch spacing and the heading trial by turn, each
 * condition placed where `mise render` wrote it from the trial and each mean
 * read from the run `mise measure` last wrote out.
 */
export const TRIALS: Readonly<Record<'coupling' | 'heading', Trial>> = {
  coupling: { given: setting(conditions.coupling, 'spacing_m'), measured: coupling },
  heading: { given: setting(conditions.heading, 'turn_deg'), measured: heading }
}

/**
 * Reads `rule` at `spacing` along the straight line between the two measured
 * spacings around it, leaving a gap where either mean is missing.
 */
export function between(rule: Rule, spacing: number): Point {
  const { points } = rule
  const found = points.findIndex(point => point.given >= spacing)
  const upper = found < 0 ? points.length - 1 : Math.max(1, found)
  const [a, b] = [points[upper - 1]!, points[upper]!]
  if (spacing <= a.given) return { ...a, given: spacing }
  if (spacing >= b.given) return { ...b, given: spacing }
  if (a.mean === null || b.mean === null) return { error: null, given: spacing, mean: null }
  const share = (spacing - a.given) / (b.given - a.given)
  return {
    error: a.error === null || b.error === null ? null : a.error + (b.error - a.error) * share,
    given: spacing,
    mean: a.mean + (b.mean - a.mean) * share
  }
}

/**
 * Writes a dash where no seed gave a reading and the mean alone for a single seed.
 */
export function reading({ error, mean }: Point): string {
  if (mean === null) return '—'
  return error === null ? mean.toFixed(2) : `${mean.toFixed(2)} ± ${error.toFixed(2)}`
}

/**
 * Lists each rule `names` holds out of `trial`, in that order, each colored
 * by its place among the chart series, the one named `inked` taking the ink
 * and no place of its own. Each rule keeps every stop, even where the trial
 * recorded no readings for a condition.
 */
export const rulesOf = (names: Names, trial: Trial, inked = ''): Rule[] => {
  let place = 0
  return Object.entries(names).map(([name, [label, short]]) => ({
    color: name === inked ? markup.TONE.ink : series(place++),
    label,
    points: Object.entries(trial.given)
      .map(([condition, given]) => {
        const point = trial.measured[name]?.[condition]
        return { error: point?.error ?? null, given, mean: point?.mean ?? null }
      })
      .toSorted((a, b) => a.given - b.given),
    short
  }))
}
