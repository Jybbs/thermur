/**
 * The five fire-front approach speeds compared in the escape cross-section,
 * in meters per second.
 */
export const SPEEDS = [0.5, 1.0, 2.0, 4.0, 8.0] as const

/**
 * One of the five fire-front approach speeds, in meters per second.
 */
export type ApproachSpeed = (typeof SPEEDS)[number]

/**
 * Summary metrics for one approach speed: fire flight (escape rule active)
 * against a paired thermal-only control (plume buoyancy and drag with no
 * escape contagion).
 */
export interface SpeedRow {
  controlHeatK    : number
  controlHeatSe   : number
  controlPol      : number
  controlPolSe    : number
  controlRadiusM  : number
  controlRadiusSe : number
  fireHeatK       : number
  fireHeatSe      : number
  firePol         : number
  firePolSe       : number
  fireRadiusM     : number
  fireRadiusSe    : number
  pulses          : number
  speedMs         : ApproachSpeed
  waveDurationS   : number
  waveSpeedMs     : number
}

/**
 * Duration of the deterministic firing-wave sequence, in seconds.
 */
export const DURATION_S = 26

/**
 * Number of paired drones evaluated in the cross-section.
 */
export const DRONE_COUNT = 78

/**
 * Default scrub timestamp showing the firing wave mid-flight, in seconds.
 */
export const INITIAL_TIME_S = 11.8

/**
 * Sweep readings across the five approach speeds: fire flight against the
 * paired thermal-only control.
 */
export const SWEEP: readonly SpeedRow[] = [
  {
    controlHeatK    : 13.4,
    controlHeatSe   : 0.95,
    controlPol      : 0.66,
    controlPolSe    : 0.04,
    controlRadiusM  : 68,
    controlRadiusSe : 8,
    fireHeatK       : 1.8,
    fireHeatSe      : 0.22,
    firePol         : 0.95,
    firePolSe       : 0.01,
    fireRadiusM     : 224,
    fireRadiusSe    : 9,
    pulses          : 2.4,
    speedMs         : 0.5,
    waveDurationS   : 3.8,
    waveSpeedMs     : 11.4
  },
  {
    controlHeatK    : 15.2,
    controlHeatSe   : 1.04,
    controlPol      : 0.59,
    controlPolSe    : 0.04,
    controlRadiusM  : 56,
    controlRadiusSe : 7,
    fireHeatK       : 2.3,
    fireHeatSe      : 0.25,
    firePol         : 0.94,
    firePolSe       : 0.01,
    fireRadiusM     : 206,
    fireRadiusSe    : 8,
    pulses          : 2.9,
    speedMs         : 1.0,
    waveDurationS   : 3.5,
    waveSpeedMs     : 13.1
  },
  {
    controlHeatK    : 16.9,
    controlHeatSe   : 1.12,
    controlPol      : 0.52,
    controlPolSe    : 0.05,
    controlRadiusM  : 48,
    controlRadiusSe : 6,
    fireHeatK       : 3.1,
    fireHeatSe      : 0.31,
    firePol         : 0.92,
    firePolSe       : 0.02,
    fireRadiusM     : 184,
    fireRadiusSe    : 10,
    pulses          : 3.1,
    speedMs         : 2.0,
    waveDurationS   : 3.1,
    waveSpeedMs     : 15.8
  },
  {
    controlHeatK    : 18.3,
    controlHeatSe   : 1.08,
    controlPol      : 0.46,
    controlPolSe    : 0.05,
    controlRadiusM  : 41,
    controlRadiusSe : 6,
    fireHeatK       : 4.7,
    fireHeatSe      : 0.42,
    firePol         : 0.87,
    firePolSe       : 0.02,
    fireRadiusM     : 152,
    fireRadiusSe    : 11,
    pulses          : 2.6,
    speedMs         : 4.0,
    waveDurationS   : 2.7,
    waveSpeedMs     : 18.6
  },
  {
    controlHeatK    : 19.4,
    controlHeatSe   : 0.92,
    controlPol      : 0.39,
    controlPolSe    : 0.06,
    controlRadiusM  : 34,
    controlRadiusSe : 5,
    fireHeatK       : 7.4,
    fireHeatSe      : 0.58,
    firePol         : 0.79,
    firePolSe       : 0.03,
    fireRadiusM     : 114,
    fireRadiusSe    : 12,
    pulses          : 1.9,
    speedMs         : 8.0,
    waveDurationS   : 2.2,
    waveSpeedMs     : 21.9
  }
]

/**
 * Looks up the sweep summary row for approach speed `speed`.
 */
export const rowFor = (speed: ApproachSpeed): SpeedRow =>
  SWEEP.find(row => row.speedMs === speed) ?? SWEEP[1]!

/**
 * One sparkline comparison descriptor for the bottom metric strip.
 */
export interface MetricCard {
  bounds   : readonly [number, number]
  ctrl     : string
  ctrlVals : readonly number[]
  delta    : string
  fire     : string
  fireVals : readonly number[]
  label    : string
  tip      : string
}

/**
 * Builds the three comparison metric descriptors for `spec`.
 */
export function metricsFor(spec: SpeedRow): readonly MetricCard[] {
  return [
    {
      bounds   : [0, 22],
      ctrl     : `CTRL +${spec.controlHeatK.toFixed(1)}K`,
      ctrlVals : SWEEP.map(row => row.controlHeatK),
      delta    : `−${(spec.controlHeatK - spec.fireHeatK).toFixed(1)}K`,
      fire     : `+${spec.fireHeatK.toFixed(1)} K`,
      fireVals : SWEEP.map(row => row.fireHeatK),
      label    : 'EXCESS HEAT',
      tip      : `FIRE +${spec.fireHeatK.toFixed(1)}±${spec.fireHeatSe.toFixed(2)}K · CTRL +${spec.controlHeatK.toFixed(1)}±${spec.controlHeatSe.toFixed(2)}K`
    },
    {
      bounds   : [0, 250],
      ctrl     : `CTRL ${spec.controlRadiusM}M`,
      ctrlVals : SWEEP.map(row => row.controlRadiusM),
      delta    : `+${spec.fireRadiusM - spec.controlRadiusM}M`,
      fire     : `${spec.fireRadiusM} M`,
      fireVals : SWEEP.map(row => row.fireRadiusM),
      label    : 'END RADIUS',
      tip      : `FIRE ${spec.fireRadiusM}±${spec.fireRadiusSe}M · CTRL ${spec.controlRadiusM}±${spec.controlRadiusSe}M`
    },
    {
      bounds   : [0.3, 1.0],
      ctrl     : `CTRL ${spec.controlPol.toFixed(2)}`,
      ctrlVals : SWEEP.map(row => row.controlPol),
      delta    : `+${(spec.firePol - spec.controlPol).toFixed(2)}`,
      fire     : spec.firePol.toFixed(2),
      fireVals : SWEEP.map(row => row.firePol),
      label    : 'POLARIZATION',
      tip      : `FIRE ${spec.firePol.toFixed(2)}±${spec.firePolSe.toFixed(2)} · CTRL ${spec.controlPol.toFixed(2)}±${spec.controlPolSe.toFixed(2)}`
    }
  ]
}
