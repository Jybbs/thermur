import swept from '../measured/still-air.json' with { type: 'json' }

import { ticks } from './scaling.ts'

/**
 * A norm as the sweep's file carries it, meaning its figure, the spread the
 * source states about it, and the system it was measured on.
 */
interface Norm {
  above: boolean
  figure: number
  spread: number | null
  system: string
  unit: string
}

/**
 * One flock size's mean and standard error, both `null` where no seed measured
 * the statistic at that size.
 */
export interface Point {
  error: number | null
  mean: number | null
  size: number
}

/**
 * A log-log slope against flock size beside its standard error, `null` where
 * the fit supplies none.
 */
interface Slope {
  error: number | null
  slope: number
}

/**
 * One normed statistic as the axis-pillar widget draws it, with its flights and
 * its control each divided by its norm, and a `null` slope where the sweep
 * fitted none.
 */
export interface Statistic {
  above: boolean
  figure: number
  fixed: readonly Point[]
  key: string
  name: string
  norm: string
  over: readonly Point[]
  pillar: readonly [string, string]
  short: string
  slope: Slope | null
  spread: number | null
  system: string
  unit: string
}

/**
 * One companion statistic without a starling norm, holding its raw means by
 * flock size and its log-log slope, `null` where the sweep fitted none.
 */
export interface Unnormed {
  key: string
  name: string
  over: readonly Point[]
  slope: Slope | null
}

const rawStats = swept.statistics as unknown as Record<string, { fixed: Point[]; flocking: Point[] }>
const rawNorms = swept.norms as unknown as Record<string, Norm>
const rawSlopes = swept.slopes as unknown as Record<string, Slope>
const rawTrend = swept.speed_by_size as { rho: number } | null

/**
 * The seven normed statistics in the order the stage lays them out, each with
 * its full name, the two rows its pillar tab reads, and the one row the narrow
 * stage reads.
 */
const NORMED = [
  { key: 'polarization', name: 'Polarization', pillar: ['Polar-', 'ization'], short: 'Polarization' },
  {
    key: 'speed_correlation_ratio',
    name: 'Speed correlation length',
    pillar: ['Speed', 'corr.'],
    short: 'Speed corr.'
  },
  { key: 'wave_speed_m_s', name: 'Turning wave speed', pillar: ['Turning', 'wave'], short: 'Turning wave' },
  { key: 'aspect_ratio', name: 'Aspect ratio', pillar: ['Aspect', 'ratio'], short: 'Aspect ratio' },
  { key: 'middle_aspect_ratio', name: 'Middle aspect ratio', pillar: ['Mid', 'aspect'], short: 'Mid aspect' },
  { key: 'border_density', name: 'Border density', pillar: ['Border', 'density'], short: 'Border density' },
  { key: 'spacing_m', name: 'Neighbor spacing', pillar: ['Neighbor', 'spacing'], short: 'Spacing' }
] as const

/**
 * The flock sizes the still-air sweep flew.
 */
export const SIZES: readonly number[] = swept.sizes

/**
 * Compact size labels for the companion charts' horizontal axes.
 */
export const SIZE_LABELS: readonly string[] = SIZES.map(size => (size >= 1000 ? `${size / 1000}K` : String(size)))

/**
 * Palette swatches for the six flock sizes from 10 through 3,000 drones.
 */
export const SERIES_SWATCHES: readonly string[] = [
  'var(--th-series-2)',
  'var(--th-series-5)',
  'var(--th-series-3)',
  'var(--th-series-4)',
  'var(--th-series-1)',
  'light-dark(var(--th-heat-4), var(--th-heat-2))'
] as const

/**
 * Lays `points` out one per size the sweep flew, in the sweep's order, reading
 * a size the series leaves out as one no seed measured, so a reader indexing
 * by size never lands on another size's point.
 */
const aligned = (points: readonly Point[] = []): Point[] =>
  SIZES.map(size => points.find(point => point.size === size) ?? { error: null, mean: null, size })

const scaled = (points: readonly Point[] | undefined, figure: number): Point[] =>
  aligned(points).map(({ error, mean, size }) => ({
    error: error === null ? null : error / figure,
    mean: mean === null ? null : mean / figure,
    size
  }))

const stated = ({ above, figure, spread }: Norm): string =>
  above ? `above ${figure}` : `${figure}${spread === null ? '' : ` ± ${spread}`}`

/**
 * The seven normed statistics read from `still-air.json`.
 */
export const STATISTICS: readonly Statistic[] = NORMED.map(entry => {
  const norm = rawNorms[entry.key]!
  const stat = rawStats[entry.key]!
  return {
    above: norm.above,
    figure: norm.figure,
    fixed: scaled(stat.fixed, norm.figure),
    key: entry.key,
    name: entry.name,
    norm: stated(norm),
    over: scaled(stat.flocking, norm.figure),
    pillar: entry.pillar,
    short: entry.short,
    slope: rawSlopes[entry.key] ?? null,
    spread: norm.spread === null ? null : norm.spread / norm.figure,
    system: norm.system,
    unit: norm.unit
  }
})

/**
 * The two unnormed companion statistics read from `still-air.json`.
 */
export const UNNORMED: readonly Unnormed[] = [
  { key: 'group_speed_m_s', name: 'Group speed' },
  { key: 'connected', name: 'Radio connectivity' }
].map(({ key, name }) => ({
  key,
  name,
  over: aligned(rawStats[key]!.flocking),
  slope: rawSlopes[key] ?? null
}))

/**
 * Spearman rank correlation of group speed with flock size beside the starling
 * norm, the flock's `null` where the sweep's flights leave it undefined.
 */
export const SPEED_BY_SIZE: { readonly flock: number | null; readonly norm: number } = {
  flock: rawTrend?.rho ?? null,
  norm: rawNorms.speed_by_size!.figure
}

/**
 * Shared logarithmic ratio domain spanning a decade either side of 1.00× norm.
 */
export const RATIOS = [0.1, 10] as const

/**
 * Logarithmic ratio grid ticks across the shared decade-either-side axis.
 */
export const RATIO_TICKS = [0.1, 0.2, 0.5, 1, 2, 5, 10] as const

/**
 * The words a count from zero through nine is spelled with.
 */
const COUNT_WORDS = ['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine'] as const

/**
 * Formats a count with US thousands separators.
 */
export const counted = (value: number): string => value.toLocaleString('en-US')

/**
 * Counts `noun` in prose, spelling a count below ten as a word and writing a
 * larger one in figures, with the plural past one.
 */
export const tallied = (count: number, noun: string): string =>
  `${COUNT_WORDS[count] ?? counted(count)} ${noun}${count === 1 ? '' : 's'}`

/**
 * Formats a ratio over its norm to two decimal places.
 */
export const ratio = (value: number): string => value.toFixed(2)

/**
 * Formats a statistic's raw mean at `sizeIndex`, including its unit when set.
 */
export const rawLabel = (stat: Statistic, sizeIndex: number): string => {
  const mean = stat.over[sizeIndex]?.mean
  if (mean === null || mean === undefined) return '—'
  const raw = mean * stat.figure
  const fixed = raw >= 10 ? raw.toFixed(1) : raw.toFixed(2)
  return stat.unit ? `${fixed} ${stat.unit}` : fixed
}

/**
 * Formats a figure with an explicit plus or minus sign to two decimal places,
 * or as a dash where the sweep leaves it undefined.
 */
export const signed = (value: number | null): string =>
  value === null ? '—' : `${value >= 0 ? '+' : '−'}${Math.abs(value).toFixed(2)}`

/**
 * Formats a log-log slope with its sign, beside its standard error where
 * `spread` is set and the fit supplies one, or as a dash where the sweep
 * fitted none.
 */
export const sloped = (slope: Slope | null, spread = false): string => {
  if (slope === null) return signed(null)
  return spread && slope.error !== null ? `${signed(slope.slope)} ± ${slope.error.toFixed(2)}` : signed(slope.slope)
}

/**
 * Keeps `value` within `[low, high]`.
 */
export const within = (value: number, [low, high]: readonly [number, number]): number =>
  Math.min(high, Math.max(low, value))

/**
 * Maps a positive value on logarithmic domain `from` onto linear range `to`.
 */
export const logOf =
  (from: readonly [number, number], to: readonly [number, number]) =>
  (value: number): number =>
    to[0] + ((Math.log10(value) - Math.log10(from[0])) / (Math.log10(from[1]) - Math.log10(from[0]))) * (to[1] - to[0])

/**
 * Computes the lower and upper norm-ratio bounds for a statistic's reference
 * band, or `null` when the norm declares neither an above-threshold nor a
 * spread.
 */
export const normBandBounds = (stat: Statistic): readonly [number, number] | null => {
  if (stat.above) return [1, RATIOS[1]]
  return stat.spread === null ? null : [1 - stat.spread, 1 + stat.spread]
}

/**
 * Computes the dock gauge bar width percentage `[6, 100]` for a ratio value on
 * the shared log axis, or `0` when unmeasured.
 */
export const ratioBarWidth = (mean: number | null): number =>
  mean === null ? 0 : Math.max(6, logOf(RATIOS, [0, 100])(within(mean, RATIOS)))

/**
 * Lays out a companion chart's vertical domain around every measured mean and
 * its standard error, with at most three round ticks inside it. The domain
 * reaches a tenth of its extent past each end, where a domain of one value
 * takes the size of that value for its extent, or one where the value is zero.
 * A chart measuring nothing reads zero to one exactly, with no margin, since
 * it draws no mean for a margin to keep off its edges.
 */
export const companionScale = (points: readonly Point[]): { high: number; low: number; ticks: number[] } => {
  const bounds = points.flatMap(({ error, mean }) => (mean === null ? [] : [mean - (error ?? 0), mean + (error ?? 0)]))
  const least = Math.min(...bounds)
  const most = Math.max(...bounds)
  const margin = (most - least || Math.abs(least) || 1) * 0.1
  const low = bounds.length > 0 ? least - margin : 0
  const high = bounds.length > 0 ? most + margin : 1
  const round = ticks(low, high)
  const stride = Math.ceil(round.length / 3)
  return { high, low, ticks: round.filter((_, index) => index % stride === 0) }
}
