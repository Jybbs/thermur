import { STATISTICS } from '../../lib/results/still-air.ts'

/**
 * Pointer reticle state for 2D magnetic ribbon capture on the desktop stage.
 */
export interface Reticle {
  active : boolean
  sIdx   : number
  x      : number
  y      : number
}

/**
 * Shared render context passed from `ResultsScaling` to its pure VNode view
 * functions.
 */
export interface StageState {
  activeAxis   : number
  activeSize   : number | null
  fixedOn      : boolean
  pinnedSize   : number | null
  reticle      : Reticle
  scrollOffset : number
  springAxis   : number
  width        : number
}

/**
 * Callbacks linking pure stage views back to `ResultsScaling` state transitions.
 */
export interface StageActions {
  onAxisChange   : (index: number) => void
  onHoverSize    : (index: number | null) => void
  onPointerLeave : () => void
  onPointerMove  : (reticle: Reticle, hoveredSize: number | null, nearestAxis: number) => void
  onStageClick   : () => void
  onTogglePin    : (index: number) => void
}

/**
 * Moves focus between metric pillar tabs with the left and right arrow keys.
 */
export const handleTabKey = (event: KeyboardEvent, index: number, onAxisChange: (axis: number) => void): void => {
  if (event.key !== 'ArrowRight' && event.key !== 'ArrowLeft') return
  event.preventDefault()
  const next   = (index + (event.key === 'ArrowRight' ? 1 : STATISTICS.length - 1)) % STATISTICS.length
  onAxisChange(next)
  const target = event.currentTarget as HTMLElement | null
  const tabs   = target?.parentElement?.querySelectorAll<HTMLElement>('[role="tab"]')
  tabs?.[next]?.focus()
}
