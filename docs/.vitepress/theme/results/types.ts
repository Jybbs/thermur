import type { Capture } from '../../lib/results/ribbons.ts'
import { STATISTICS } from '../../lib/results/still-air.ts'

/**
 * Shared render context passed from `ResultsScaling` to its pure VNode view
 * functions, `panel` naming the element the pillar tabs control.
 */
export interface StageState {
  activeAxis: number
  activeSize: number | null
  capture: Capture | null
  fixedOn: boolean
  narrow: boolean
  panel: string
  pinnedSize: number | null
  scrollOffset: number
  springAxis: number
  width: number
}

/**
 * Callbacks linking pure stage views back to `ResultsScaling` state transitions.
 */
export interface StageActions {
  onAxisChange: (index: number) => void
  onHoverSize: (index: number | null) => void
  onPointerLeave: () => void
  onPointerMove: (capture: Capture) => void
  onPress: (capture: Capture) => void
  onTogglePin: (index: number) => void
}

/**
 * Moves the selection between metric pillar tabs with the arrow keys along the
 * row or column they stand in, and to either end with Home and End.
 */
export const handleTabKey = (
  event: KeyboardEvent,
  index: number,
  vertical: boolean,
  onAxisChange: (axis: number) => void
): void => {
  const count = STATISTICS.length
  const next = {
    End: count - 1,
    Home: 0,
    [vertical ? 'ArrowDown' : 'ArrowRight']: (index + 1) % count,
    [vertical ? 'ArrowUp' : 'ArrowLeft']: (index + count - 1) % count
  }[event.key]
  if (next === undefined) return
  event.preventDefault()
  onAxisChange(next)
  const target = event.currentTarget as HTMLElement | null
  target?.parentElement?.querySelectorAll<HTMLElement>('[role="tab"]')[next]?.focus()
}
