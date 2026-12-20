import swept from '../measured/still-air.json' with { type: 'json' }

/**
 * One flock size's mean and standard error, both `null` where no seed measured
 * the statistic at that size.
 */
interface Point {
  error : number | null
  mean  : number | null
  size  : number
}

/**
 * One normed statistic as the axis-pillar widget draws it, with its flights and
 * fixed-speed control scaled over its norm and its slope on logarithmic axes.
 */
export interface Statistic {
  above  : boolean
  figure : number
  fixed  : readonly Point[]
  flocks : number | null
  key    : string
  name   : string
  norm   : string
  over   : readonly Point[]
  slope  : { error: number, slope: number }
  spread : number | null
  system : string
  unit   : string
}

/**
 * One companion statistic without a starling norm, holding its raw means by
 * flock size and its log-log slope.
 */
export interface Unnormed {
  key   : string
  name  : string
  over  : readonly Point[]
  slope : { error: number, slope: number }
}

interface RawPoint {
  error : number | null
  mean  : number | null
  size  : number
}

interface RawNorm {
  above  : boolean
  figure : number
  flocks : number | null
  spread : number | null
  system : string
  unit   : string
}

const rawStats  = swept.statistics as unknown as Record<string, { fixed: RawPoint[], flocking: RawPoint[] }>
const rawNorms  = swept.norms as unknown as Record<string, RawNorm>
const rawSlopes = swept.slopes as unknown as Record<string, { error: number, slope: number }>

/**
 * The six flock sizes the still-air sweep flew.
 */
export const SIZES: readonly number[] = swept.sizes

/**
 * Compact uppercase size labels for the companion charts' horizontal axes.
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
 * Two-line pillar tab labels shown above the desktop horizontal stage.
 */
export const PILLAR_LABELS: Readonly<Record<string, readonly [string, string]>> = {
  aspect_ratio            : ['Aspect', 'ratio'],
  border_density          : ['Border', 'density'],
  middle_aspect_ratio     : ['Mid', 'aspect'],
  polarization            : ['Polar-', 'ization'],
  spacing_m               : ['Neighbor', 'spacing'],
  speed_correlation_ratio : ['Speed', 'corr.'],
  wave_speed_m_s          : ['Turning', 'wave']
}

/**
 * Compact single-line axis labels shown beside the rotated narrow stage.
 */
export const MOBILE_LABELS: Readonly<Record<string, string>> = {
  aspect_ratio            : 'Aspect ratio',
  border_density          : 'Border density',
  middle_aspect_ratio     : 'Mid aspect',
  polarization            : 'Polarization',
  spacing_m               : 'Spacing',
  speed_correlation_ratio : 'Speed corr.',
  wave_speed_m_s          : 'Turning wave'
}

/**
 * The seven normed statistics in the order the axis-pillar stage lays them out.
 */
const NORMED_ORDER: readonly (readonly [string, string])[] = [
  ['polarization', 'Polarization'],
  ['speed_correlation_ratio', 'Speed correlation length'],
  ['wave_speed_m_s', 'Turning wave speed'],
  ['aspect_ratio', 'Aspect ratio'],
  ['middle_aspect_ratio', 'Middle aspect ratio'],
  ['border_density', 'Border density'],
  ['spacing_m', 'Neighbor spacing']
]

const scaled = (points: readonly RawPoint[], figure: number): Point[] =>
  points.map(({ error, mean, size }) => ({
    error : error === null ? null : error / figure,
    mean  : mean === null ? null : mean / figure,
    size
  }))

const stated = ({ above, figure, spread, unit }: RawNorm): string =>
  above ? `above ${figure}` : `${figure}${spread === null ? '' : ` ± ${spread}`}${unit === '' ? '' : ` ${unit}`}`

/**
 * The seven normed statistics read from `still-air.json`.
 */
export const STATISTICS: readonly Statistic[] = NORMED_ORDER.map(([key, name]) => {
  const norm = rawNorms[key]!
  const stat = rawStats[key]!
  return {
    above  : norm.above,
    figure : norm.figure,
    fixed  : scaled(stat.fixed, norm.figure),
    flocks : norm.flocks,
    key,
    name,
    norm   : stated(norm),
    over   : scaled(stat.flocking, norm.figure),
    slope  : rawSlopes[key]!,
    spread : norm.spread === null ? null : norm.spread / norm.figure,
    system : norm.system,
    unit   : norm.unit
  }
})

/**
 * The two unnormed companion statistics read from `still-air.json`.
 */
export const UNNORMED: readonly Unnormed[] = [
  {
    key   : 'group_speed_m_s',
    name  : 'Group speed',
    over  : scaled(rawStats.group_speed_m_s!.flocking, 1),
    slope : rawSlopes.group_speed_m_s!
  },
  {
    key   : 'connected',
    name  : 'Radio connectivity',
    over  : scaled(rawStats.connected!.flocking, 1),
    slope : rawSlopes.connected!
  }
]

/**
 * Spearman rank correlation of group speed with flock size beside the starling
 * norm.
 */
export const SPEED_BY_SIZE = {
  flock : swept.speed_by_size.rho,
  norm  : rawNorms.speed_by_size!.figure
} as const

/**
 * Shared logarithmic ratio domain spanning a decade either side of 1.00× norm.
 */
export const RATIOS = [0.1, 10] as const

/**
 * Logarithmic ratio grid ticks across the shared decade-either-side axis.
 */
export const RATIO_TICKS = [0.1, 0.2, 0.5, 1, 2, 5, 10] as const

/**
 * Formats a count with US thousands separators.
 */
export const counted = (value: number): string => value.toLocaleString('en-US')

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
  const raw   = mean * stat.figure
  const fixed = raw >= 10 ? raw.toFixed(1) : raw.toFixed(2)
  return stat.unit ? `${fixed} ${stat.unit}` : fixed
}

/**
 * Formats a log-log slope with an explicit plus or minus sign.
 */
export const signed = (value: number): string => `${value >= 0 ? '+' : '−'}${Math.abs(value).toFixed(2)}`

/**
 * Keeps `value` within `[low, high]`.
 */
export const within = (value: number, [low, high]: readonly [number, number]): number =>
  Math.min(high, Math.max(low, value))

/**
 * Maps a positive value on logarithmic domain `from` onto linear range `to`.
 */
export const logOf = (from: readonly [number, number], to: readonly [number, number]) =>
  (value: number): number =>
    to[0] + (Math.log10(value) - Math.log10(from[0])) / (Math.log10(from[1]) - Math.log10(from[0])) * (to[1] - to[0])

/**
 * Computes the lower and upper norm-ratio bounds for a statistic's reference
 * band, or `null` when the norm declares neither an above-threshold nor a
 * spread.
 */
export const normBandBounds = (stat: Statistic): readonly [number, number] | null => {
  const low  = stat.above ? 1 : stat.spread === null ? null : 1 - stat.spread
  const high = stat.above ? RATIOS[1] : stat.spread === null ? null : 1 + stat.spread
  return low === null || high === null ? null : [low, high]
}

/**
 * Computes the dock gauge bar width percentage `[6, 100]` for a ratio value on
 * the shared log axis, or `0` when unmeasured.
 */
export const ratioBarWidth = (mean: number | null): number => {
  if (mean === null) return 0
  const span = Math.log10(RATIOS[1]) - Math.log10(RATIOS[0])
  const pct  = (Math.log10(within(mean, RATIOS)) - Math.log10(RATIOS[0])) / span * 100
  return Math.min(100, Math.max(6, pct))
}
