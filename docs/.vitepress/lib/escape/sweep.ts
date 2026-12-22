import record from '../measured/escape.json' with { type: 'json' }

/**
 * A statistic's mean and standard error across the seeds that measured it,
 * both `null` where none did.
 */
export interface Reading {
  error: number | null
  mean: number | null
  seeds: number
}

/**
 * One path's flight at one approach speed: the statistics across seeds beside
 * the first seed's recording, its counts, radius, and mean east position at
 * every kept frame over every drone, and its `track` of shown drones, each
 * row a flat run of east position, height, and alarm state by drone.
 */
export interface PathRecord {
  alarmed: readonly number[]
  center_x_m: readonly number[]
  end_polarization: Reading
  end_radius_m: Reading
  excess_k: Reading
  firing: readonly number[]
  radius_m: readonly number[]
  track: readonly (readonly number[])[]
}

/**
 * The fire flight and the thermal-only control at one approach speed, beside
 * the fire flight's pulse count and first pulse speed.
 */
export interface SpeedRecord {
  fire: PathRecord
  firing_pulses: Reading
  front_speed_m_s: Reading
  speed_m_s: number
  thermal: PathRecord
}

/**
 * One sparkline comparison descriptor for the bottom metric strip.
 */
export interface MetricCard {
  bounds: readonly [number, number]
  ctrl: string
  ctrlVals: readonly number[]
  delta: string
  fire: string
  fireVals: readonly number[]
  label: string
  tip: string
}

/**
 * The statistics each metric column compares, with the unit and the decimal
 * places each prints.
 */
const METRICS = [
  { digits: 1, key: 'excess_k', label: 'EXCESS HEAT', unit: 'K' },
  { digits: 0, key: 'end_radius_m', label: 'END RADIUS', unit: 'M' },
  { digits: 2, key: 'end_polarization', label: 'POLARIZATION', unit: '' }
] as const

/**
 * The recorded fire sweep, one entry per approach speed.
 */
export const SWEEP: readonly SpeedRecord[] = record.speeds

/**
 * The fire-front approach speeds the sweep flew, in meters per second.
 */
export const SPEEDS: readonly number[] = SWEEP.map(row => row.speed_m_s)

/**
 * Time between the frames the recording counts, in seconds.
 */
export const FRAME_S = record.frame_s

/**
 * Time between the positions the recording keeps, in seconds.
 */
export const TRACK_S = record.track_s

/**
 * Length of each recorded flight, in seconds.
 */
export const DURATION_S = SWEEP[0]!.fire.firing.length * FRAME_S

/**
 * Number of drones each flight flew.
 */
export const DRONE_COUNT = record.drones

/**
 * Number of drones whose positions the recording keeps.
 */
export const SHOWN_COUNT = SWEEP[0]!.fire.track[0]!.length / 3

/**
 * Number of seeds each statistic reads.
 */
export const SEED_COUNT = record.seeds

/**
 * The front's potential temperature excess, in kelvin, and the scale of the
 * hyperbolic tangent carrying it to zero ahead, in meters.
 */
export const FRONT = { anomalyK: record.anomaly_k, edgeM: record.edge_m } as const

/**
 * Looks up the sweep entry for approach speed `speed`, the first where the
 * sweep flew no such speed.
 */
export const rowFor = (speed: number): SpeedRecord => SWEEP.find(row => row.speed_m_s === speed) ?? SWEEP[0]!

/**
 * Prints `value` to `digits` places, or a dash where no seed measured it.
 */
export const printed = (value: number | null, digits: number): string => value?.toFixed(digits) ?? '—'

/**
 * Builds the three comparison metric descriptors for `spec`.
 */
export function metricsFor(spec: SpeedRecord): readonly MetricCard[] {
  return METRICS.map(({ digits, key, label, unit }) => {
    const fire = spec.fire[key]
    const ctrl = spec.thermal[key]
    const fireVals = SWEEP.map(row => row.fire[key].mean ?? 0)
    const ctrlVals = SWEEP.map(row => row.thermal[key].mean ?? 0)
    const both = [...fireVals, ...ctrlVals]
    const low = Math.min(...both)
    const high = Math.max(...both)
    const pad = (high - low) * 0.1 || 1
    const change = (fire.mean ?? 0) - (ctrl.mean ?? 0)
    const spread = (reading: Reading) => `${printed(reading.mean, digits)}±${printed(reading.error, digits)}${unit}`
    return {
      bounds: [low - pad, high + pad],
      ctrl: `CTRL ${printed(ctrl.mean, digits)}${unit}`,
      ctrlVals,
      delta: `${change < 0 ? '−' : '+'}${Math.abs(change).toFixed(digits)}${unit}`,
      fire: `${printed(fire.mean, digits)}${unit === '' ? '' : ` ${unit}`}`,
      fireVals,
      label,
      tip: `FIRE ${spread(fire)} · CTRL ${spread(ctrl)}`
    }
  })
}
