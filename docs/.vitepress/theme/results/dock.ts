import { type VNode, h } from 'vue'

import { bandPath, smoothPath } from '../../lib/results/ribbons.ts'
import {
  SERIES_SWATCHES,
  SIZES,
  SIZE_LABELS,
  SPEED_BY_SIZE,
  STATISTICS,
  type Unnormed,
  counted,
  ratio,
  ratioBarWidth,
  rawLabel,
  signed
} from '../../lib/results/still-air.ts'
import type { StageActions, StageState } from './types.ts'

const MINI_X = (index: number): number => 44 + index / (SIZES.length - 1) * 360
const HIT_W  = Math.max(24, 360 / (SIZES.length - 1) * 0.9)

/**
 * Renders the docked six-flock readout bar beneath the axis-pillar canvas.
 */
export const renderDock = (state: StageState, actions: StageActions): VNode => {
  const stat = STATISTICS[state.activeAxis]!
  return h('div', { class: 'sb-dock' }, [
    h('div', { class: 'sb-dock-top' }, [
      h('div', { class: 'sb-dock-title' }, [
        h('span', { class: 'sb-dock-name' }, stat.name),
        h('span', { class: 'sb-dock-meta' }, `Norm ${stat.norm} (${stat.system})`)
      ]),
      h('span', { class: 'sb-dock-meta' }, [
        'Click any flock size to pin · ',
        h('span', { class: 'sb-sym' }, 'β'),
        ` ${signed(stat.slope.slope)} ± ${stat.slope.error.toFixed(2)}`
      ])
    ]),
    h('div', { class: 'sb-dock-grid' }, SIZES.map((size, sIdx) => {
      const mean     = stat.over[sIdx]!.mean
      const pct      = ratioBarWidth(mean)
      const isActive = state.activeSize === sIdx
      const isDim    = state.activeSize !== null && state.activeSize !== sIdx
      return h('button', {
        'aria-pressed' : String(state.pinnedSize === sIdx),
        'class'        : 'sb-dock-btn',
        'data-active'  : String(isActive),
        'data-dim'     : String(isDim),
        'onBlur'       : () => actions.onHoverSize(null),
        'onClick'      : () => actions.onTogglePin(sIdx),
        'onFocus'      : () => actions.onHoverSize(sIdx),
        'onMouseenter' : () => actions.onHoverSize(sIdx),
        'onMouseleave' : () => actions.onHoverSize(null),
        'style'        : `--sb-swatch: ${SERIES_SWATCHES[sIdx]!}`,
        'type'         : 'button'
      }, [
        h('div', { class: 'sb-db-top' }, [
          h('span', { class: 'sb-db-id' }, [
            h('span', { 'aria-hidden': 'true', 'class': 'sb-db-dot' }),
            h('span', counted(size))
          ]),
          h('span', { class: 'sb-db-ratio' }, mean === null ? '—' : `${ratio(mean)}×`)
        ]),
        h('div', { class: 'sb-db-foot' }, [
          h('span', { class: 'sb-db-raw' }, rawLabel(stat, sIdx)),
          h('span', { 'aria-hidden': 'true', 'class': 'sb-db-bar-track' }, [
            h('span', { class: 'sb-db-bar-fill', style: `width:${pct.toFixed(1)}%` })
          ])
        ])
      ])
    }))
  ])
}

const renderMiniPoints = (
  mids: { x: number, y: number }[],
  activeSize: number | null,
  actions: Pick<StageActions, 'onHoverSize' | 'onTogglePin'>
): VNode[] => [
  ...mids.map((pt, index) => {
    const isActive = activeSize === index
    return h('g', { opacity: activeSize !== null && activeSize !== index ? 0.25 : 1 }, [
      h('circle', {
        'class'        : 'sb-node',
        'cx'           : pt.x,
        'cy'           : pt.y,
        'fill'         : SERIES_SWATCHES[index]!,
        'r'            : isActive ? 5.5 : 4,
        'stroke'       : 'var(--vp-c-bg-soft)',
        'stroke-width' : 1.5
      }),
      h('text', {
        'fill'        : isActive ? 'var(--vp-c-text-1)' : 'var(--vp-c-text-2)',
        'font-family' : 'var(--vp-font-family-mono)',
        'font-size'   : 9.5,
        'font-weight' : isActive ? 600 : 400,
        'text-anchor' : 'middle',
        'x'           : pt.x,
        'y'           : 79
      }, SIZE_LABELS[index]!)
    ])
  }),
  ...mids.map((pt, index) => h('rect', {
    fill         : 'transparent',
    height       : 84,
    onClick      : () => actions.onTogglePin(index),
    onMouseenter : () => actions.onHoverSize(index),
    onMouseleave : () => actions.onHoverSize(null),
    style        : 'cursor: pointer',
    width        : HIT_W,
    x            : pt.x - HIT_W / 2,
    y            : 0
  }))
]

/**
 * Renders one companion chart for an unnormed statistic (`group_speed_m_s` or
 * `connected`), synchronized with the hovered or pinned flock size.
 */
export const renderCompanionChart = (
  stat: Unnormed,
  panelIndex: number,
  activeSize: number | null,
  actions: Pick<StageActions, 'onHoverSize' | 'onTogglePin'>
): VNode => {
  const means = stat.over.map(point => point.mean ?? 0)
  const low   = panelIndex === 0 ? 8 : 0.25
  const high  = panelIndex === 0 ? 9.8 : 0.95
  const yAt   = (value: number): number => 62 - (value - low) / (high - low) * 50
  const mids  = stat.over.map((point, index) => ({ x: MINI_X(index), y: yAt(point.mean ?? low) }))
  const highs = stat.over.map((point, index) => ({ x: MINI_X(index), y: yAt(Math.min(high, (point.mean ?? low) + (point.error ?? 0))) }))
  const lows  = stat.over.map((point, index) => ({ x: MINI_X(index), y: yAt(Math.max(low, (point.mean ?? low) - (point.error ?? 0))) }))
  const ticks = panelIndex === 0 ? [8.5, 9, 9.5] : [0.4, 0.6, 0.8]

  return h('div', { class: 'sb-mini' }, [
    h('div', { class: 'sb-mini-head' }, [
      h('span', { class: 'sb-mini-title' }, stat.name),
      h('span', { class: 'sb-mini-note' }, panelIndex === 0
        ? [h('span', { class: 'sb-sym' }, 'ρ'), ` = ${SPEED_BY_SIZE.flock.toFixed(2)} (starlings ${SPEED_BY_SIZE.norm.toFixed(2)})`]
        : ['share in main link · ', h('span', { class: 'sb-sym' }, 'β'), ` ${signed(stat.slope.slope)}`])
    ]),
    h('svg', { 'aria-label': `${stat.name} across six flock sizes`, 'class': 'sb-mini-svg', 'role': 'img', 'viewBox': '0 0 420 84' }, [
      ...ticks.map(tick => h('g', [
        h('line', { 'stroke': 'var(--vp-c-divider)', 'stroke-width': 1, 'x1': 44, 'x2': 404, 'y1': yAt(tick), 'y2': yAt(tick) }),
        h('text', {
          'fill'        : 'var(--vp-c-text-2)',
          'font-family' : 'var(--vp-font-family-mono)',
          'font-size'   : 9.5,
          'text-anchor' : 'end',
          'x'           : 37,
          'y'           : yAt(tick) + 3
        }, panelIndex === 0 ? tick.toFixed(1) : `${Math.round(tick * 100)}%`)
      ])),
      h('path', { 'd': bandPath(highs, lows, false), 'fill': 'var(--vp-c-text-1)', 'fill-opacity': 0.12 }),
      h('path', { 'd': smoothPath(mids, false), 'fill': 'none', 'stroke': 'var(--vp-c-text-2)', 'stroke-width': 1.8 }),
      ...renderMiniPoints(mids, activeSize, actions),
      activeSize !== null && h('text', {
        'fill'        : 'var(--vp-c-text-1)',
        'font-family' : 'var(--vp-font-family-mono)',
        'font-size'   : 10,
        'font-weight' : 600,
        'text-anchor' : 'middle',
        'x'           : mids[activeSize]!.x,
        'y'           : Math.max(11, mids[activeSize]!.y - 9)
      }, panelIndex === 0 ? `${means[activeSize]!.toFixed(2)} m/s` : `${Math.round(means[activeSize]! * 100)}%`)
    ])
  ])
}
