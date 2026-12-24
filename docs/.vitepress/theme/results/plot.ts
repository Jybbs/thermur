import { type VNode, h } from 'vue'

import { type Capture, type Coord, type Field, bandPath, captureRibbon, smoothPath } from '../../lib/results/ribbons.ts'
import { RATIOS, SERIES_SWATCHES, SIZES, STATISTICS, counted, ratio, within } from '../../lib/results/still-air.ts'
import type { StageActions, StageState } from './types.ts'

/**
 * A point of one ribbon on one metric axis, beside its ratio over the norm.
 */
interface Mark extends Coord {
  axis: number
  value: number
}

/**
 * One flock size's ribbon: its means, the edges of its ±1 SE band, and its
 * fixed-speed control where that overlay is on.
 */
export interface Ribbon {
  fixed: Mark[]
  lowers: Coord[]
  mids: Mark[]
  uppers: Coord[]
}

/**
 * The widths of a ribbon's line and the radii of its nodes, in pixels.
 */
export interface Weight {
  node: { active: number; axis: number; idle: number }
  stroke: { active: number; idle: number }
}

/**
 * How far, in pixels, each flock size's ribbon shifts from the next at the full
 * scroll offset.
 */
const PARALLAX = 1.15

const offScale = (value: number): boolean => value < RATIOS[0] || value > RATIOS[1]

const renderArrow = (
  mark: Mark,
  vertical: boolean,
  radius: number,
  fill: string,
  color: string,
  name: string
): VNode => {
  const toward = mark.value > RATIOS[1] ? 1 : -1
  const [dx, dy] = vertical ? [toward, 0] : [0, -toward]
  const corner = (along: number, across: number): string =>
    `${(mark.x + dx * along - dy * across).toFixed(1)},${(mark.y + dy * along + dx * across).toFixed(1)}`
  return h(
    'path',
    {
      class: 'sb-offscale',
      d: `M${corner(radius * 1.6, 0)} L${corner(-radius, radius * 1.2)} L${corner(-radius, -radius * 1.2)} Z`,
      fill,
      stroke: color,
      'stroke-width': 1.6
    },
    [h('title', `${name} ${ratio(mark.value)}×, past the axis`)]
  )
}

/**
 * Lays out each flock size's ribbon through `place`, leaving out a metric no
 * seed measured. Scrolling shifts each size across the metric axes rather than
 * along them, so every mark keeps the position of its value.
 */
export const buildRibbons = (
  place: (axis: number, value: number) => Coord,
  state: Pick<StageState, 'fixedOn' | 'scrollOffset'>,
  vertical: boolean
): Ribbon[] =>
  SIZES.map((_, size) => {
    const shift = state.scrollOffset * (size - (SIZES.length - 1) / 2) * PARALLAX
    const at = (axis: number, value: number): Coord => {
      const { x, y } = place(axis, within(value, RATIOS))
      return vertical ? { x, y: y + shift } : { x: x + shift, y }
    }
    const marks = (side: 'fixed' | 'over'): (Mark & { error: number })[] =>
      STATISTICS.flatMap((stat, axis) => {
        const { error, mean } = stat[side][size]!
        return mean === null ? [] : [{ ...at(axis, mean), axis, error: error ?? 0, value: mean }]
      })
    const mids = marks('over')
    return {
      fixed: state.fixedOn ? marks('fixed') : [],
      lowers: mids.map(mark => at(mark.axis, mark.value - mark.error)),
      mids,
      uppers: mids.map(mark => at(mark.axis, mark.value + mark.error))
    }
  })

const renderNodes = ({ mids }: Ribbon, size: number, state: StageState, vertical: boolean, weight: Weight): VNode[] => {
  const color = SERIES_SWATCHES[size]!
  const isActive = state.activeSize === size
  return mids.map(mark => {
    const lit = state.activeAxis === mark.axis
    const radius = isActive ? weight.node.active : lit ? weight.node.axis : weight.node.idle
    const fill = lit || isActive ? color : 'var(--vp-c-bg-soft)'
    return offScale(mark.value)
      ? renderArrow(mark, vertical, radius, fill, color, `${counted(SIZES[size]!)} drones`)
      : h('circle', {
          class: 'sb-node',
          cx: mark.x,
          cy: mark.y,
          fill,
          r: radius,
          stroke: color,
          'stroke-width': 1.7
        })
  })
}

const renderStrokes = (
  { fixed, mids }: Ribbon,
  size: number,
  state: StageState,
  vertical: boolean,
  weight: Weight
): (VNode | false)[] => {
  const color = SERIES_SWATCHES[size]!
  const isActive = state.activeSize === size
  const line = smoothPath(mids, vertical)
  const stroke = { fill: 'none', stroke: color }
  return [
    fixed.length > 0 &&
      h('path', {
        ...stroke,
        class: 'sb-ribbon-fixed',
        d: smoothPath(fixed, vertical),
        'stroke-dasharray': '5 4',
        'stroke-opacity': 0.85,
        'stroke-width': isActive ? 2 : 1.3
      }),
    isActive && h('path', { ...stroke, d: line, 'stroke-linecap': 'round', 'stroke-opacity': 0.25, 'stroke-width': 8 }),
    h('path', {
      ...stroke,
      class: 'sb-ribbon-stroke',
      d: line,
      'stroke-linecap': 'round',
      'stroke-width': isActive ? weight.stroke.active : weight.stroke.idle
    })
  ]
}

/**
 * Draws every ribbon, its band, its control, and its nodes, a mark past either
 * end of the axis as a triangle pointing the way it left.
 */
export const renderRibbons = (ribbons: Ribbon[], state: StageState, vertical: boolean, weight: Weight): VNode =>
  h(
    'g',
    ribbons.map((ribbon, size) => {
      const color = SERIES_SWATCHES[size]!
      const isActive = state.activeSize === size
      const isDim = state.activeSize !== null && !isActive
      return h('g', { class: 'sb-ribbon-group', opacity: isDim ? 0.14 : 1 }, [
        h('path', {
          class: 'sb-ribbon-band',
          d: bandPath(ribbon.uppers, ribbon.lowers, vertical),
          fill: color,
          'fill-opacity': isActive ? 0.3 : 0.12
        }),
        ...renderStrokes(ribbon, size, state, vertical, weight),
        ...ribbon.fixed
          .filter(mark => offScale(mark.value))
          .map(mark => renderArrow(mark, vertical, weight.node.idle, 'var(--vp-c-bg)', color, 'Fixed-speed')),
        ...renderNodes(ribbon, size, state, vertical, weight)
      ])
    })
  )

/**
 * Draws the reticle over a captured ribbon, its label naming the flock size and
 * the ratio, held between `left` and `right`.
 */
export const renderReticle = (capture: Capture | null, left: number, right: number): VNode | null => {
  if (capture === null || capture.ribbon === null) return null
  const { axis, ribbon, x, y } = capture
  const mean = STATISTICS[axis]!.over[ribbon]!.mean
  const label = `${counted(SIZES[ribbon]!)} · ${mean === null ? '—' : `${ratio(mean)}×`}`
  const pillWidth = Math.max(106, label.length * 6.6 + 16)
  const pillX = within(x, [left + pillWidth / 2, right - pillWidth / 2])
  const pillY = y > 52 ? y - 30 : y + 14
  const color = SERIES_SWATCHES[ribbon]!
  return h('g', { 'aria-hidden': 'true', class: 'sb-reticle', style: 'pointer-events: none' }, [
    h('circle', { cx: x, cy: y, fill: color, 'fill-opacity': 0.24, r: 11 }),
    h('circle', { cx: x, cy: y, fill: color, r: 4.8, stroke: 'var(--vp-c-bg)', 'stroke-width': 2 }),
    h('rect', {
      fill: 'var(--vp-c-bg)',
      height: 20,
      rx: 6,
      stroke: color,
      'stroke-width': 1.3,
      width: pillWidth,
      x: pillX - pillWidth / 2,
      y: pillY
    }),
    h(
      'text',
      {
        fill: 'var(--vp-c-text-1)',
        'font-family': 'var(--vp-font-family-mono)',
        'font-size': 9.4,
        'font-weight': 600,
        'text-anchor': 'middle',
        x: pillX,
        y: pillY + 13.3
      },
      label
    )
  ])
}

/**
 * Makes the pointer listeners of a stage drawn `width` by `height`, reading
 * each event in the drawing's own coordinates against its ribbons.
 */
export const stageListeners = (
  field: Field,
  frame: { height: number; width: number },
  actions: StageActions
): { onClick: (event: MouseEvent) => void; onPointerleave: () => void; onPointermove: (event: MouseEvent) => void } => {
  const read = (act: (capture: Capture) => void) => (event: MouseEvent) => {
    const rect = (event.currentTarget as SVGSVGElement).getBoundingClientRect()
    if (rect.width <= 0 || rect.height <= 0) return
    act(
      captureRibbon(field, {
        x: ((event.clientX - rect.left) / rect.width) * frame.width,
        y: ((event.clientY - rect.top) / rect.height) * frame.height
      })
    )
  }
  return {
    onClick: read(actions.onPress),
    onPointerleave: actions.onPointerLeave,
    onPointermove: read(actions.onPointerMove)
  }
}
