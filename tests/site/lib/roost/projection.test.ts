// @vitest-environment happy-dom
import { describe, expect, it, vi } from 'vitest'

import { Marks } from '../../../../docs/.vitepress/lib/canvas/marks.ts'
import { Tones } from '../../../../docs/.vitepress/lib/canvas/tones.ts'
import * as camera from '../../../../docs/.vitepress/lib/roost/camera.ts'
import { CEILING, ROOST } from '../../../../docs/.vitepress/lib/roost/flight.ts'
import { Roost3DPart, type Roost3DReading } from '../../../../docs/.vitepress/lib/roost/projection.ts'
import { browser } from '../../common/browser.ts'
import { geometry } from '../../common/front.ts'

function part(): {
  part: Roost3DPart
  readings: Roost3DReading[]
  stand: ReturnType<typeof browser>
} {
  const stand = browser()
  const tones = new Tones()
  const marks = new Marks(['M0 0Z', 'M1 1Z', 'M2 2Z'], tones)
  const readings: Roost3DReading[] = []
  return {
    part: new Roost3DPart(reading => readings.push(reading), marks, tones),
    readings,
    stand
  }
}

describe('Roost3DPart camera presets', () => {
  it('auto-rotates only in orbit mode and keeps follow, horizon, and overhead steady', () => {
    const { part: scene, stand } = part()
    const g = geometry()

    scene.setMode('orbit')
    scene.paint(stand.pen, g, 1)
    const orbitBefore = scene.facing
    scene.step(0.5)
    scene.paint(stand.pen, g, 1)
    expect(scene.facing).toBeGreaterThan(orbitBefore)

    for (const steady of ['follow', 'horizon', 'top'] as const satisfies readonly camera.CameraMode[]) {
      scene.setMode(steady)
      scene.paint(stand.pen, g, 1)
      const before = scene.facing
      scene.step(0.5)
      scene.paint(stand.pen, g, 1)
      expect(scene.facing).toBe(before)
    }
  })

  it('applies interactive drag offsets, clamps pitch, and resets offsets on preset switch', () => {
    const { part: scene, stand } = part()
    const g = geometry()

    scene.setMode('horizon')
    scene.paint(stand.pen, g, 1)
    const baseFacing = scene.facing
    const basePitch = scene.pitch

    scene.drag(0.35, 5)
    scene.paint(stand.pen, g, 1)
    expect(scene.facing).toBeCloseTo(baseFacing + 0.35, 6)
    expect(scene.pitch).toBeGreaterThan(basePitch)
    expect(scene.pitch).toBeLessThanOrEqual(1.4)

    scene.setMode('horizon')
    scene.paint(stand.pen, g, 1)
    expect(scene.facing).toBeCloseTo(baseFacing, 6)
    expect(scene.pitch).toBeCloseTo(basePitch, 6)
  })
})

describe('Roost3DPart follow framing', () => {
  it('centers the ringed drone in follow mode, whatever its height', () => {
    const { part: scene, stand } = part()

    scene.setMode('follow')
    scene.paint(stand.pen, geometry({ h: 500, w: 1000 }), 1)

    const [x, y] = vi.mocked(stand.pen.arc).mock.calls.at(-1)!
    expect(x).toBeCloseTo(500, 0)
    expect(y).toBeCloseTo(260, 0)
  })

  const stages = [
    { h: 374, w: 356 },
    { h: 500, w: 976 }
  ]

  it.each(stages.flatMap(stage => [20, ROOST.height, CEILING].map(followZ => ({ followZ, h: stage.h, w: stage.w }))))(
    'holds the ground under a drone $followZ m up above the presets on a $w by $h stage',
    ({ followZ, h, w }) => {
      const aimed: camera.Camera = { across: 0, away: 1, down: 0, facing: 0, pitch: 0, scale: 1, x: 0, y: 0 }
      const rig: camera.CameraRig = {
        dragFacing: 0,
        dragPitch: 0,
        followX: ROOST.east,
        followY: ROOST.north,
        followZ,
        mode: 'follow',
        orbit: 0
      }
      const drone = new Float32Array(3)
      const ground = new Float32Array(3)

      camera.aimCamera(aimed, rig, w, h)
      camera.projectPoint(aimed, rig.followX, rig.followY, followZ, drone)
      camera.projectPoint(aimed, rig.followX, rig.followY, 0, ground)

      expect(drone[1]).toBeCloseTo(h * 0.52, 0)
      expect(ground[1]).toBeGreaterThan(drone[1]!)
      expect(ground[1]).toBeLessThanOrEqual(h - 55)
    }
  )
})

describe('Roost3DPart painting and stepping', () => {
  it('pre-steps into an established murmuration and emits readings at EVERY intervals', () => {
    const { part: scene, readings } = part()
    const latest = readings.at(-1)!
    expect(readings.length).toBeGreaterThan(1)
    expect(latest.seconds).toBeGreaterThan(0)
    expect(latest.polarization).not.toBeNull()
    expect(latest.spacing).toBeGreaterThan(0)

    const before = readings.length
    scene.step(0.05)
    expect(readings.length).toBe(before)
    scene.step(0.1)
    scene.step(0.15)
    expect(readings.length).toBe(before + 1)
  })

  it('paints sky, disk, grid, altitude ring, drops, stems, trails, birds, and leader ring', () => {
    const { part: scene, stand } = part()
    document.documentElement.style.setProperty('--vp-font-family-mono', 'JetBrains Mono')
    scene.paint(stand.pen, geometry({ h: 420, scheme: 'dark', w: 400 }), 1)
    document.documentElement.style.removeProperty('--vp-font-family-mono')
    scene.paint(stand.pen, geometry({ h: 500, scheme: 'light', w: 1000 }), 2)

    expect(stand.pen.fillRect).toHaveBeenCalled()
    expect(stand.pen.stroke).toHaveBeenCalled()
    expect(stand.pen.arc).toHaveBeenCalledWith(expect.any(Number), expect.any(Number), 15, 0, Math.PI * 2)
    expect(stand.pen.fillText).toHaveBeenCalledWith('N', expect.any(Number), expect.any(Number))
  })
})
