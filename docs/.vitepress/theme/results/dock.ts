import { type VNode, h } from 'vue'

import { type Coord, bandPath, smoothPath } from '../../lib/results/ribbons.ts'
import {
  SERIES_SWATCHES,
  SIZES,
  SIZE_LABELS,
  SPEED_BY_SIZE,
  STATISTICS,
  type Statistic,
  type Unnormed,
  companionScale,
  counted,
  ratio,
  ratioBarWidth,
  rawLabel,
  signed,
  sloped,
  within
} from '../../lib/results/still-air.ts'
import type { StageActions, StageState } from './types.ts'

/**
 * A companion chart's note beside its title, and how it writes an axis tick and
 * one size's mean.
 */
interface Companion {
  note: (stat: Unnormed) => (VNode | string)[]
  tick: (value: number) => string
  value: (value: number) => string
}

const MINI = { left: 40, span: 264, width: 320 } as const
const miniStep = SIZES.length > 1 ? MINI.span / (SIZES.length - 1) : MINI.span
const miniX = (index: number): number => (SIZES.length > 1 ? MINI.left + index * miniStep : MINI.left + MINI.span / 2)
const symbol = (letter: string): VNode => h('span', { class: 'sb-sym' }, letter)
const percent = (value: number): string => `${Math.round(value * 100)}%`
const COMPANIONS: Readonly<Record<string, Companion>> = {
  connected: {
    note: stat => ['share in the largest radio group · ', symbol('β'), ` ${sloped(stat.slope)}`],
    tick: percent,
    value: percent
  },
  group_speed_m_s: {
    note: () => [symbol('ρ'), ` ${signed(SPEED_BY_SIZE.flock)} (starlings ${signed(SPEED_BY_SIZE.norm)})`],
    tick: value => value.toFixed(1),
    value: value => `${value.toFixed(2)} m/s`
  }
}

const renderCard = (stat: Statistic, index: number, state: StageState, actions: StageActions): VNode => {
  const mean = stat.over[index]!.mean
  const isActive = state.activeSize === index
  return h(
    'button',
    {
      'aria-pressed': String(state.pinnedSize === index),
      class: 'sb-dock-btn',
      'data-active': String(isActive),
      'data-dim': String(state.activeSize !== null && !isActive),
      onBlur: () => actions.onHoverSize(null),
      onClick: () => actions.onTogglePin(index),
      onFocus: () => actions.onHoverSize(index),
      onMouseenter: () => actions.onHoverSize(index),
      onMouseleave: () => actions.onHoverSize(null),
      style: `--sb-swatch: ${SERIES_SWATCHES[index]!}`,
      type: 'button'
    },
    [
      h('div', { class: 'sb-db-top' }, [
        h('span', { class: 'sb-db-id' }, [
          h('span', { 'aria-hidden': 'true', class: 'sb-db-dot' }),
          h('span', [counted(SIZES[index]!), h('span', { class: 'visually-hidden' }, ' drones')])
        ]),
        h('span', { class: 'sb-db-ratio' }, mean === null ? '—' : `${ratio(mean)}×`)
      ]),
      h('div', { class: 'sb-db-foot' }, [
        h('span', { class: 'sb-db-raw' }, rawLabel(stat, index)),
        h('span', { 'aria-hidden': 'true', class: 'sb-db-bar-track' }, [
          h('span', { class: 'sb-db-bar-fill', style: `width:${ratioBarWidth(mean).toFixed(1)}%` })
        ])
      ])
    ]
  )
}

const renderDockTop = (stat: Statistic): VNode =>
  h('div', { class: 'sb-dock-top' }, [
    h('div', { class: 'sb-dock-title' }, [
      h('span', { class: 'sb-dock-name' }, stat.name),
      h('span', { class: 'sb-dock-meta' }, [
        `Norm ${stat.norm}`,
        stat.unit && h('span', { class: 'sb-sym' }, ` ${stat.unit}`),
        ` (${stat.system})`
      ])
    ]),
    h('span', { class: 'sb-dock-meta' }, [
      'Click any flock size to pin · ',
      symbol('β'),
      ` ${sloped(stat.slope, true)}`
    ])
  ])

/**
 * Renders the docked readout bar of each flock size beneath the axis-pillar
 * canvas, the panel the pillar tabs control.
 */
export const renderDock = (state: StageState, actions: StageActions): VNode => {
  const stat = STATISTICS[state.activeAxis]!
  return h('div', { 'aria-label': stat.name, class: 'sb-dock', id: state.panel, role: 'tabpanel' }, [
    renderDockTop(stat),
    h(
      'div',
      { class: 'sb-dock-grid' },
      SIZES.map((_, index) => renderCard(stat, index, state, actions))
    )
  ])
}

const renderMiniPoints = (
  mids: (Coord & { size: number })[],
  activeSize: number | null,
  actions: Pick<StageActions, 'onHoverSize' | 'onTogglePin'>
): VNode[] => [
  ...mids.map(({ size, x, y }) => {
    const isActive = activeSize === size
    return h('g', { opacity: activeSize !== null && !isActive ? 0.25 : 1 }, [
      h('circle', {
        class: 'sb-node',
        cx: x,
        cy: y,
        fill: SERIES_SWATCHES[size]!,
        r: isActive ? 5.5 : 4,
        stroke: 'var(--vp-c-bg-soft)',
        'stroke-width': 1.5
      }),
      h(
        'text',
        {
          fill: isActive ? 'var(--vp-c-text-1)' : 'var(--vp-c-text-2)',
          'font-family': 'var(--vp-font-family-mono)',
          'font-size': 9.5,
          'font-weight': isActive ? 600 : 400,
          'text-anchor': 'middle',
          x,
          y: 79
        },
        SIZE_LABELS[size]!
      )
    ])
  }),
  ...mids.map(({ size, x }) =>
    h('rect', {
      class: 'sb-mini-hit',
      fill: 'transparent',
      height: 84,
      onClick: () => actions.onTogglePin(size),
      onMouseenter: () => actions.onHoverSize(size),
      onMouseleave: () => actions.onHoverSize(null),
      style: 'cursor: pointer',
      width: miniStep * 0.9,
      x: x - miniStep * 0.45,
      y: 0
    })
  )
]

const renderMiniGrid = (ticks: number[], format: (value: number) => string, yAt: (value: number) => number): VNode[] =>
  ticks.map(tick =>
    h('g', [
      h('line', {
        stroke: 'var(--vp-c-divider)',
        'stroke-width': 1,
        x1: MINI.left,
        x2: MINI.left + MINI.span,
        y1: yAt(tick),
        y2: yAt(tick)
      }),
      h(
        'text',
        {
          fill: 'var(--vp-c-text-2)',
          'font-family': 'var(--vp-font-family-mono)',
          'font-size': 9.5,
          'text-anchor': 'end',
          x: MINI.left - 7,
          y: yAt(tick) + 3
        },
        format(tick)
      )
    ])
  )

const renderMiniValue = (label: string, x: number, y: number): VNode =>
  h(
    'text',
    {
      class: 'sb-mini-value',
      fill: 'var(--vp-c-text-1)',
      'font-family': 'var(--vp-font-family-mono)',
      'font-size': 10,
      'font-weight': 600,
      'text-anchor': 'middle',
      x: within(x, [MINI.left + 34, MINI.width - 34]),
      y: Math.max(9, y - 9)
    },
    label
  )

/**
 * Names a companion chart by its statistic and its mean at each flock size.
 */
const miniName = ({ name, over }: Unnormed, value: Companion['value']): string => {
  const readings = over.map(
    ({ mean }, size) => `${counted(SIZES[size]!)} drones ${mean === null ? 'not measured' : value(mean)}`
  )
  const across = over.length === 1 ? 'one flock size' : `${counted(over.length)} flock sizes`
  return `${name} across ${across}: ${readings.join(', ')}`
}

/**
 * Renders one companion chart for an unnormed statistic (`group_speed_m_s` or
 * `connected`), synchronized with the hovered or pinned flock size.
 */
export const renderCompanionChart = (
  stat: Unnormed,
  activeSize: number | null,
  actions: Pick<StageActions, 'onHoverSize' | 'onTogglePin'>
): VNode => {
  const companion = COMPANIONS[stat.key]!
  const { high, low, ticks } = companionScale(stat.over)
  const yAt = (value: number): number => 62 - ((value - low) / (high - low)) * 50
  const measured = stat.over.flatMap(({ error, mean }, size) =>
    mean === null ? [] : [{ error: error ?? 0, mean, size, x: miniX(size) }]
  )
  const mids = measured.map(({ mean, size, x }) => ({ size, x, y: yAt(mean) }))
  const highs = measured.map(({ error, mean, x }) => ({ x, y: yAt(mean + error) }))
  const lows = measured.map(({ error, mean, x }) => ({ x, y: yAt(mean - error) }))
  const active = measured.find(point => point.size === activeSize)

  return h('div', { class: 'sb-mini' }, [
    h('div', { class: 'sb-mini-head' }, [
      h('span', { class: 'sb-mini-title' }, stat.name),
      h('span', { class: 'sb-mini-note' }, companion.note(stat))
    ]),
    h(
      'svg',
      {
        'aria-label': miniName(stat, companion.value),
        class: 'sb-mini-svg',
        role: 'img',
        viewBox: `0 0 ${MINI.width} 84`
      },
      [
        ...renderMiniGrid(ticks, companion.tick, yAt),
        h('path', { d: bandPath(highs, lows, false), fill: 'var(--vp-c-text-1)', 'fill-opacity': 0.12 }),
        h('path', { d: smoothPath(mids, false), fill: 'none', stroke: 'var(--vp-c-text-2)', 'stroke-width': 1.8 }),
        ...renderMiniPoints(mids, activeSize, actions),
        active && renderMiniValue(companion.value(active.mean), active.x, yAt(active.mean))
      ]
    )
  ])
}
