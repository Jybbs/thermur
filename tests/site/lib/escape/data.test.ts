import { describe, expect, it } from 'vitest'

import { frameAt, peakShare, peakTime, pulseProfile } from '../../../../docs/.vitepress/lib/escape/data.ts'
import { EXTENT, HEAT_K, heatReach, markStep } from '../../../../docs/.vitepress/lib/escape/drawing.ts'
import * as sweep from '../../../../docs/.vitepress/lib/escape/sweep.ts'
import record from '../../../../docs/.vitepress/lib/measured/escape.json' with { type: 'json' }

const FRAMES = record.speeds[0]!.fire.firing.length

describe('the recorded fire sweep', () => {
  it('lists the speeds, lengths, and counts the recording holds', () => {
    expect(sweep.SPEEDS).toEqual(record.speeds.map(row => row.speed_m_s))
    expect(sweep.DURATION_S).toBe(FRAMES * record.frame_s)
    expect(sweep.DRONE_COUNT).toBe(record.drones)
    expect(sweep.SHOWN_COUNT).toBe(record.speeds[0]!.fire.track[0]!.length / 3)
    expect(sweep.rowFor(-1)).toBe(sweep.SWEEP[0])
  })

  it.each(record.speeds)('prints the recorded means at $speed_m_s m/s', row => {
    const cards = sweep.metricsFor(sweep.rowFor(row.speed_m_s))
    expect(cards.map(card => card.fire)).toEqual([
      `${row.fire.excess_k.mean.toFixed(1)} K`,
      `${row.fire.end_radius_m.mean.toFixed(0)} M`,
      row.fire.end_polarization.mean.toFixed(2)
    ])
    for (const card of cards) {
      expect(card.bounds[0]).toBeLessThan(Math.min(...card.fireVals, ...card.ctrlVals))
      expect(card.bounds[1]).toBeGreaterThan(Math.max(...card.fireVals, ...card.ctrlVals))
    }
  })

  it.each([
    [1.25, 1, '1.3'],
    [null, 1, '—']
  ])('prints %s to %i places as %s', (value, digits, text) => {
    expect(sweep.printed(value, digits)).toBe(text)
  })
})

describe('a frame of the recorded flights', () => {
  const speed = sweep.SPEEDS[0]!
  const fire = record.speeds[0]!.fire

  it('reads the recorded positions and counts at a recorded moment', () => {
    const frame = frameAt(speed, 10)
    const moment = fire.track[10 / record.track_s - 1]!
    const kept = 10 / record.frame_s - 1
    expect(frame.drones).toHaveLength(sweep.SHOWN_COUNT)
    expect(frame.control).toHaveLength(sweep.SHOWN_COUNT)
    expect(frame.drones[0]).toMatchObject({ state: moment[2], x: moment[0], z: moment[1] })
    expect(frame.firing).toBe(fire.firing[kept])
    expect(frame.alarmed).toBe(fire.alarmed[kept])
    expect(frame.frontX).toBe(speed * 10)
    expect(frame.aheadM).toBe(Math.round(fire.center_x_m[kept]! - speed * 10))
    expect(frame.ctrlRadiusM).toBe(record.speeds[0]!.thermal.radius_m[kept])
  })

  it('places a drone between the recorded moments about it', () => {
    const frame = frameAt(speed, 1.5 * record.track_s)
    const [first, second] = [fire.track[0]!, fire.track[1]!]
    expect(frame.drones[0]!.x).toBeCloseTo((first[0]! + second[0]!) / 2)
    expect(frame.drones[0]!.dx).toBe(second[0]! - first[0]!)
  })

  it.each([
    [-5, 0],
    [sweep.DURATION_S + 20, sweep.DURATION_S]
  ])('holds time %s within the flight', (time, held) => {
    expect(frameAt(speed, time).t).toBe(held)
  })

  it('samples the share alarmed or firing at every kept frame', () => {
    const profile = pulseProfile(speed)
    expect(profile).toHaveLength(FRAMES)
    expect(profile.at(-1)!.t).toBe(sweep.DURATION_S)
    expect(profile[9]!.v).toBe((fire.alarmed[9]! + fire.firing[9]!) / record.drones)
    expect(peakShare()).toBeGreaterThanOrEqual(Math.max(...profile.map(sample => sample.v)))
    expect(profile.find(sample => sample.t === peakTime(speed))!.v).toBe(Math.max(...profile.map(sample => sample.v)))
  })
})

describe('the drawing’s geometry', () => {
  it('holds every shown drone inside its extent', () => {
    const [west, east] = EXTENT.east
    const moments = record.speeds.flatMap(row => [...row.fire.track, ...row.thermal.track])
    const easts = moments.flatMap(moment => moment.filter((_, at) => at % 3 === 0))
    expect(Math.min(...easts)).toBeGreaterThanOrEqual(west)
    expect(Math.max(...easts)).toBeLessThanOrEqual(east)
  })

  it.each(HEAT_K)('places the +%i K edge where the front’s profile holds that excess', kelvin => {
    const excess = (record.anomaly_k * (1 - Math.tanh(heatReach(kelvin) / record.edge_m))) / 2
    expect(excess).toBeCloseTo(kelvin)
  })

  it.each([
    [100, 20],
    [240, 50],
    [1300, 500]
  ])('marks a span of %i m every %i m', (span, step) => {
    expect(markStep(span)).toBe(step)
  })
})
