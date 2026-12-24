/**
 * What a spring reads and writes: the position it moves toward, the position it
 * holds, and whether motion stands still.
 */
export interface Sprung {
  held: () => boolean
  position: { value: number }
  target: { value: number }
}

/**
 * Glides `position` onto `target` as a damped spring on the frame loop,
 * jumping there at once while motion is held. `sync` starts a glide after the
 * target or the hold changes, and `stop` cancels one in flight.
 */
export const createSpring = ({ held, position, target }: Sprung): { stop: () => void; sync: () => void } => {
  let velocity = 0
  let frame = 0
  let last = 0

  const rest = (): void => {
    position.value = target.value
    velocity = 0
    last = 0
  }

  const step = (now: number): void => {
    frame = 0
    if (held()) return rest()
    const elapsed = last === 0 ? 1 / 60 : Math.min(0.04, (now - last) / 1000)
    last = now
    velocity = (velocity + (target.value - position.value) * 200 * elapsed) * Math.exp(-22 * elapsed)
    position.value += velocity * elapsed
    if (Math.abs(target.value - position.value) < 0.002 && Math.abs(velocity) < 0.005) return rest()
    frame = requestAnimationFrame(step)
  }

  const stop = (): void => {
    if (frame) cancelAnimationFrame(frame)
    frame = 0
  }

  const sync = (): void => {
    if (held()) {
      stop()
      rest()
    } else if (!frame) {
      last = 0
      frame = requestAnimationFrame(step)
    }
  }

  return { stop, sync }
}
