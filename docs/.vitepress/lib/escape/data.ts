import { clamp, mulberry, smoothstep } from '../common.ts'
import threat                          from '../rendered/threat.json' with { type: 'json' }
import {
  type ApproachSpeed,
  DRONE_COUNT,
  DURATION_S,
  type SpeedRow,
  rowFor
} from './sweep.ts'

/**
 * Alarm state of one drone in the excitable medium: 0 normal, 1 alerted,
 * 2 escaping (firing wave), 3 refractory.
 */
type DroneState = 0 | 1 | 2 | 3

/**
 * Instantaneous kinematics of one paired drone across the fire-escape flock
 * (`x`, `y`, `vx`, `vy`) and the thermal-only control (`cx`, `cy`, `cvx`,
 * `cvy`).
 */
export interface DroneSnap {
  cheatK : number
  cvx    : number
  cvy    : number
  cx     : number
  cy     : number
  heatK  : number
  rank   : number
  state  : DroneState
  vx     : number
  vy     : number
  x      : number
  y      : number
}

/**
 * Evaluated state of both flocks and the advancing front at time `t`, in
 * seconds.
 */
export interface WaveFrame {
  alertCount  : number
  ctrlHeatK   : number
  ctrlPol     : number
  ctrlRadiusM : number
  drones      : readonly DroneSnap[]
  edges       : readonly (readonly [number, number])[]
  escapeCount : number
  fireHeatK   : number
  firePol     : number
  fireRadiusM : number
  frontX      : number
  t           : number
  waveFrontX  : number | null
}

/**
 * One sample of the firing-wave pulse profile at time `t` and normalized share
 * `v`.
 */
export interface PulseSample {
  t : number
  v : number
}

/**
 * Initial rest position and phase parameters for one seeded drone.
 */
interface SeedDrone {
  angle : number
  drift : number
  ox    : number
  oy    : number
  phase : number
}

/**
 * Shared time-step context passed to per-drone kinematics evaluation.
 */
interface StepContext {
  frontX   : number
  spec     : SpeedRow
  speed    : ApproachSpeed
  t        : number
  triggerT : number
  waveV    : number
}

/**
 * Peak thermal anomaly of the parametric threat, in kelvin.
 */
const ANOMALY_K = threat.anomaly_k

/**
 * Deterministic rest layout of the 78 paired drones, sorted from the leading
 * edge nearest the advancing fire front to the far edge.
 */
const SEEDS: readonly SeedDrone[] = (() => {
  const rand = mulberry(6624)
  const list: SeedDrone[] = []
  for (let index = 0; index < DRONE_COUNT; index++) {
    const a = rand() * Math.PI * 2
    const r = Math.sqrt(rand())
    list.push({
      angle : (rand() - 0.5) * 0.14,
      drift : (rand() - 0.5) * 1.4,
      ox    : Math.cos(a) * r * 68,
      oy    : Math.sin(a) * r * 36,
      phase : rand() * Math.PI * 2
    })
  }
  return list.toSorted((left, right) => left.ox - right.ox)
})()

/**
 * Precomputed nearest-neighbor edges in the rest configuration for drawing
 * topological contagion chords during the firing wave.
 */
const TOPO_EDGES: readonly (readonly [number, number])[] = (() => {
  const edges: [number, number][] = []
  for (let index = 0; index < SEEDS.length; index++) {
    const a     = SEEDS[index]!
    const dists = SEEDS.map((b, other) => ({ d: Math.hypot(a.ox - b.ox, a.oy - b.oy), other }))
      .filter(pair => pair.other !== index)
      .toSorted((left, right) => left.d - right.d)
      .slice(0, 3)
    for (const { other } of dists) {
      if (index < other) edges.push([index, other])
    }
  }
  return edges
})()

/**
 * Classifies one drone's Markov alarm state from time elapsed since the wave
 * reached its depth.
 */
function alarmState(since: number, durationS: number): DroneState {
  if (since >= -0.65 && since < 0) return 1
  if (since >= 0 && since < durationS) return 2
  return since >= durationS ? 3 : 0
}

/**
 * Evaluates one paired drone's fire-escape and thermal-control kinematics.
 */
function evalDrone(seed: SeedDrone, rank: number, ctx: StepContext): { distC: number, distF: number, snap: DroneSnap } {
  const { frontX, spec, speed, t, triggerT, waveV } = ctx
  const since = t - (triggerT + (seed.ox + 68) / waveV)
  const state = alarmState(since, spec.waveDurationS)
  const esc   = smoothstep(0, 3.8, since)
  const bank  = Math.sin(smoothstep(0, spec.waveDurationS, since) * Math.PI)
  const baseX = 186 + seed.ox + Math.sin(t * 0.45 + seed.phase) * 4.5
  const baseY = 6 + seed.oy + Math.cos(t * 0.38 + seed.phase) * 3.5

  const x       = baseX + esc * (spec.fireRadiusM - 95) * 0.85 + Math.sin(t * 0.6 + seed.phase) * 2.5
  const y       = baseY - esc * (24 + 0.18 * seed.oy) - bank * 11
  const heading = -0.22 * esc - 0.55 * bank + seed.angle * (1 - 0.35 * esc)
  const distF   = Math.max(8, x - frontX)
  const heatK   = Math.min(
    ANOMALY_K,
    ANOMALY_K * Math.exp(-Math.max(0, distF - 18) / (36 + speed * 4)) * (1 - 0.55 * esc)
    + (state === 2 ? spec.fireHeatK * 0.45 : 0)
  )

  const engulf   = smoothstep(triggerT - 0.5, triggerT + 9.5, t)
  const swirlA   = t * (0.9 + 0.22 * speed) + seed.phase * 2.1
  const scatter  = engulf * (22 + speed * 3.2)
  const cx       = baseX + engulf * (spec.controlRadiusM * 0.32 - 38) + Math.cos(swirlA) * scatter * 0.65
  const cy       = baseY + Math.sin(swirlA) * scatter * 0.72 + seed.drift * engulf * 12
  const cHeading = seed.angle + engulf * Math.sin(swirlA) * (1.4 + (1 - spec.controlPol) * 1.9)
  const distC    = Math.max(4, Math.abs(cx - frontX))
  const cheatK   = Math.min(ANOMALY_K, ANOMALY_K * Math.exp(-Math.max(0, distC - 14) / 48) * (0.35 + 0.65 * engulf))

  return {
    distC,
    distF,
    snap: {
      cheatK,
      cvx : Math.cos(cHeading),
      cvy : Math.sin(cHeading),
      cx,
      cy,
      heatK,
      rank,
      state,
      vx  : Math.cos(heading),
      vy  : Math.sin(heading),
      x,
      y
    }
  }
}

/**
 * Evaluates both the fire (escape-active) flock and the thermal-only control
 * flock at time `tRaw` (0..26 s) for approach speed `speed`.
 */
export function frameAt(tRaw: number, speed: ApproachSpeed): WaveFrame {
  const t        = clamp(tRaw, 0, DURATION_S)
  const spec     = rowFor(speed)
  const frontX   = 44 + t * (4.2 + speed * 2.15)
  const triggerT = Math.max(2.6, 8.2 - Math.log2(speed * 2) * 1.35)
  const ctx      = { frontX, spec, speed, t, triggerT, waveV: spec.waveSpeedMs * 1.45 }

  const evaluated = SEEDS.map((seed, rank) => evalDrone(seed, rank, ctx))
  const drones    = evaluated.map(item => item.snap)
  const count     = drones.length
  const settle    = smoothstep(triggerT + 2, DURATION_S - 2, t)

  const fireHeatK = Math.max(0.1, drones.reduce((acc, d) => acc + d.heatK, 0) / count)
  const ctrlHeatK = Math.max(0.2, drones.reduce((acc, d) => acc + d.cheatK, 0) / count)
  const fireDist  = Math.round(evaluated.reduce((acc, item) => acc + item.distF, 0) / count)
  const ctrlDist  = Math.round(evaluated.reduce((acc, item) => acc + item.distC, 0) / count)
  const rawFPol   = Math.hypot(drones.reduce((a, d) => a + d.vx, 0), drones.reduce((a, d) => a + d.vy, 0)) / count
  const rawCPol   = Math.hypot(drones.reduce((a, d) => a + d.cvx, 0), drones.reduce((a, d) => a + d.cvy, 0)) / count
  const escaping  = drones.filter(d => d.state === 2)
  const edges     = TOPO_EDGES.filter(([a, b]) => {
    const sa = drones[a]!.state
    const sb = drones[b]!.state
    return (sa === 1 || sa === 2) && (sb === 1 || sb === 2)
  })

  return {
    alertCount  : drones.filter(d => d.state === 1).length,
    ctrlHeatK,
    ctrlPol     : clamp(rawCPol * (1 - 0.55 * settle) + spec.controlPol * (0.55 * settle), 0.28, 0.97),
    ctrlRadiusM : ctrlDist,
    drones,
    edges,
    escapeCount : escaping.length,
    fireHeatK,
    firePol     : clamp(rawFPol * (1 - 0.45 * settle) + spec.firePol * (0.45 * settle), 0.55, 0.99),
    fireRadiusM : fireDist,
    frontX,
    t,
    waveFrontX  : escaping.length > 0 ? Math.max(...escaping.map(d => d.x)) : null
  }
}

/**
 * Samples the firing-wave share across the full sequence for the scrubbed
 * seismograph band.
 */
export function pulseProfile(speed: ApproachSpeed, samples = 88): readonly PulseSample[] {
  const out: PulseSample[] = []
  for (let index = 0; index < samples; index++) {
    const t     = (index / (samples - 1)) * DURATION_S
    const frame = frameAt(t, speed)
    const share = (frame.escapeCount + frame.alertCount * 0.45) / frame.drones.length
    out.push({ t, v: share })
  }
  return out
}
