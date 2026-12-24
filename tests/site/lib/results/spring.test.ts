import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { createSpring } from '../../../../docs/.vitepress/lib/results/spring.ts'

let frames: FrameRequestCallback[] = []

const run = (steps: number): void => {
  let time = 16
  for (let step = 0; step < steps && frames.length > 0; step += 1) {
    frames.shift()!(time)
    time += 16
  }
}

const sprung = (held: () => boolean) => {
  const position = { value: 0 }
  const target = { value: 3 }
  return { position, spring: createSpring({ held, position, target }), target }
}

beforeEach(() => {
  frames = []
  vi.stubGlobal(
    'requestAnimationFrame',
    vi.fn<(callback: FrameRequestCallback) => number>(callback => {
      frames.push(callback)
      return frames.length
    })
  )
  vi.stubGlobal('cancelAnimationFrame', vi.fn<(id: number) => void>())
})

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('createSpring', () => {
  it('glides onto its target over frames, starting one loop however often it syncs', () => {
    const { position, spring } = sprung(() => false)

    spring.sync()
    spring.sync()
    expect(frames).toHaveLength(1)
    run(1)
    expect(position.value).toBeGreaterThan(0)
    expect(position.value).toBeLessThan(3)

    run(200)
    expect(position.value).toBe(3)
    expect(frames).toHaveLength(0)
  })

  it('jumps to its target without a frame while motion is held', () => {
    const { position, spring } = sprung(() => true)

    spring.sync()

    expect(position.value).toBe(3)
    expect(frames).toHaveLength(0)
  })

  it('rests on its target when motion is held during a glide', () => {
    let held = false
    const { position, spring } = sprung(() => held)

    spring.sync()
    run(1)
    held = true
    run(1)

    expect(position.value).toBe(3)
    expect(frames).toHaveLength(0)
  })

  it('cancels the frame in flight when stopped', () => {
    const { spring } = sprung(() => false)

    spring.stop()
    expect(cancelAnimationFrame).not.toHaveBeenCalled()
    spring.sync()
    spring.stop()

    expect(cancelAnimationFrame).toHaveBeenCalledExactlyOnceWith(1)
  })
})
