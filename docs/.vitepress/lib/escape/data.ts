import { clamp } from '../common.ts'
import { DRONE_COUNT, DURATION_S, FRAME_S, type PathRecord, SWEEP, TRACK_S, rowFor } from './sweep.ts'

/**
 * Alarm state of one drone in the excitable medium: 0 resting, 1 alarmed,
 * 2 firing, 3 refractory.
 */
type DroneState = 0 | 1 | 2 | 3

/**
 * One shown drone at one moment: its east position and height in meters, its
 * displacement over the recorded interval about that moment, and its alarm
 * state.
 */
export interface DroneSnap {
  dx: number
  dz: number
  state: DroneState
  x: number
  z: number
}

/**
 * Both recorded flights and the front at time `t`, in seconds.
 */
export interface WaveFrame {
  alarmed: number
  aheadM: number
  control: readonly DroneSnap[]
  ctrlRadiusM: number
  drones: readonly DroneSnap[]
  firing: number
  frontX: number
  t: number
}

/**
 * The share of the flock alarmed or firing at time `t`.
 */
export interface PulseSample {
  t: number
  v: number
}

/**
 * The share of the flock alarmed or firing at kept frame `frame` of `path`.
 */
const shareAt = (frame: number, path: PathRecord): number => (path.alarmed[frame]! + path.firing[frame]!) / DRONE_COUNT

/**
 * Reads the shown drones of `path` at time `t`, interpolating each position
 * between the two recorded moments about it and holding the first recorded
 * one before it.
 */
function shownAt(path: PathRecord, t: number): readonly DroneSnap[] {
  const last = path.track.length - 1
  const place = clamp(t / TRACK_S - 1, 0, last)
  const before = Math.floor(place)
  const after = Math.min(last, before + 1)
  const share = place - before
  const from = path.track[before]!
  const to = path.track[after]!
  const earlier = path.track[before === after ? Math.max(0, before - 1) : before]!

  return Array.from({ length: from.length / 3 }, (_, drone) => {
    const at = drone * 3
    return {
      dx: to[at]! - earlier[at]!,
      dz: to[at + 1]! - earlier[at + 1]!,
      state: from[at + 2] as DroneState,
      x: from[at]! + (to[at]! - from[at]!) * share,
      z: from[at + 1]! + (to[at + 1]! - from[at + 1]!) * share
    }
  })
}

/**
 * Reads the recorded flights at approach speed `speed` and time `time`, held
 * within the flight.
 */
export function frameAt(speed: number, time: number): WaveFrame {
  const t = clamp(time, 0, DURATION_S)
  const spec = rowFor(speed)
  const frame = clamp(Math.round(t / FRAME_S) - 1, 0, spec.fire.firing.length - 1)
  const frontX = spec.speed_m_s * t

  return {
    aheadM: Math.round(spec.fire.center_x_m[frame]! - frontX),
    alarmed: spec.fire.alarmed[frame]!,
    control: shownAt(spec.thermal, t),
    ctrlRadiusM: spec.thermal.radius_m[frame]!,
    drones: shownAt(spec.fire, t),
    firing: spec.fire.firing[frame]!,
    frontX,
    t
  }
}

/**
 * Samples the share of the flock alarmed or firing at every kept frame of the
 * fire flight at `speed`.
 */
export function pulseProfile(speed: number): readonly PulseSample[] {
  const { fire } = rowFor(speed)
  return fire.firing.map((_, frame) => ({ t: (frame + 1) * FRAME_S, v: shareAt(frame, fire) }))
}

/**
 * Finds the first time the fire flight at `speed` holds its largest share of
 * drones alarmed or firing, in seconds.
 */
export function peakTime(speed: number): number {
  const profile = pulseProfile(speed)
  const peak = Math.max(...profile.map(sample => sample.v))
  return profile.find(sample => sample.v === peak)!.t
}

/**
 * The largest share of drones alarmed or firing at any frame of any speed.
 */
export const peakShare = (): number =>
  Math.max(...SWEEP.flatMap(row => row.fire.firing.map((_, frame) => shareAt(frame, row.fire))))
