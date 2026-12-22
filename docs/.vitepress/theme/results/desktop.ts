import { type VNode, h } from 'vue'

import {
  RATIOS,
  RATIO_TICKS,
  STATISTICS,
  logOf,
  normBandBounds,
  signed,
  within
} from '../../lib/results/still-air.ts'
import { type Weight, buildRibbons, renderReticle, renderRibbons, stageListeners } from './plot.ts'
import type { StageActions, StageState } from './types.ts'
import { handleTabKey } from './types.ts'

const LEFT = 62
const RIGHT = 34
const HEIGHT = 336
const WEIGHT: Weight = { node: { active: 5, axis: 4.3, idle: 3 }, stroke: { active: 3.3, idle: 2.1 } }
const yScale = logOf(RATIOS, [302, 18])
const ratioY = (value: number): number => yScale(within(value, RATIOS))

const renderPillarRail = (state: StageState, axisX: (i: number) => number, actions: StageActions): VNode =>
  h(
    'div',
    { 'aria-label': 'Metric pillars', class: 'sb-pillar-rail', role: 'tablist' },
    STATISTICS.map((stat, index) =>
      h(
        'button',
        {
          'aria-controls': state.panel,
          'aria-selected': String(state.activeAxis === index),
          class: 'sb-pillar-tab',
          onClick: () => actions.onAxisChange(index),
          onFocus: () => actions.onAxisChange(index),
          onKeydown: (event: KeyboardEvent) => handleTabKey(event, index, false, actions.onAxisChange),
          onMouseenter: () => actions.onAxisChange(index),
          role: 'tab',
          style: `--sb-ax-left: ${((axisX(index) / state.width) * 100).toFixed(3)}%`,
          tabindex: state.activeAxis === index ? 0 : -1,
          type: 'button'
        },
        stat.pillar.map(line => h('span', line))
      )
    )
  )

const renderGridlines = (width: number, axisX: (i: number) => number): VNode[] => {
  const normY = ratioY(1)
  return [
    h(
      'g',
      { 'aria-hidden': 'true' },
      RATIO_TICKS.map(tick => {
        const y = ratioY(tick)
        const isNorm = tick === 1
        return h('g', [
          h('line', {
            stroke: isNorm ? 'var(--th-lead)' : 'var(--vp-c-divider)',
            'stroke-dasharray': isNorm ? '6 4' : undefined,
            'stroke-opacity': isNorm ? 0.9 : 0.7,
            'stroke-width': isNorm ? 1.6 : 1,
            x1: 52,
            x2: width - RIGHT + 10,
            y1: y,
            y2: y
          }),
          h(
            'text',
            {
              fill: isNorm ? 'var(--vp-c-text-1)' : 'var(--vp-c-text-2)',
              'font-family': 'var(--vp-font-family-mono)',
              'font-size': isNorm ? 11 : 10,
              'font-weight': isNorm ? 600 : 400,
              'text-anchor': 'end',
              x: 46,
              y: y + 3.5
            },
            isNorm ? '1×' : `${tick}×`
          )
        ])
      })
    ),
    h('g', { 'aria-hidden': 'true' }, [
      h('rect', {
        fill: 'var(--vp-c-bg-soft)',
        height: 16,
        rx: 4,
        width: 136,
        x: (axisX(3) + axisX(4)) / 2 - 68,
        y: normY - 8
      }),
      h(
        'text',
        {
          fill: 'var(--th-lead)',
          'font-family': 'var(--vp-font-family-mono)',
          'font-size': 9,
          'font-weight': 600,
          'text-anchor': 'middle',
          x: (axisX(3) + axisX(4)) / 2,
          y: normY + 3
        },
        '1.00× STARLING NORM'
      )
    ])
  ]
}

const renderAxes = (activeAxis: number, axisX: (i: number) => number): VNode =>
  h(
    'g',
    STATISTICS.map((stat, index) => {
      const x = axisX(index)
      const isActive = activeAxis === index
      const bounds = normBandBounds(stat)
      const bandRect =
        bounds === null
          ? null
          : h('rect', {
              class: 'sb-norm-band',
              fill: 'var(--vp-c-text-1)',
              'fill-opacity': isActive ? 0.16 : 0.08,
              height: Math.max(2, ratioY(bounds[0]) - ratioY(bounds[1])),
              rx: 4,
              width: 16,
              x: x - 8,
              y: ratioY(bounds[1])
            })
      return h('g', [
        bandRect,
        h('line', {
          stroke: isActive ? 'var(--vp-c-text-1)' : 'var(--vp-c-divider)',
          'stroke-opacity': isActive ? 0.65 : 0.85,
          'stroke-width': isActive ? 1.5 : 1,
          x1: x,
          x2: x,
          y1: 14,
          y2: 306
        }),
        h(
          'text',
          {
            fill: isActive ? 'var(--vp-c-text-1)' : 'var(--vp-c-text-2)',
            'font-family': 'var(--vp-font-family-mono)',
            'font-size': 9.2,
            'font-weight': isActive ? 600 : 400,
            'text-anchor': 'middle',
            x,
            y: 326
          },
          `β ${signed(stat.slope.slope)}`
        )
      ])
    })
  )

/**
 * Renders the desktop horizontal seven-pillar stage with spring column
 * spotlight, magnetic 2D ribbon proximity capture, and scroll-layer depth.
 */
export const renderDesktopStage = (state: StageState, actions: StageActions): VNode => {
  const span = Math.max(240, state.width - LEFT - RIGHT)
  const step = span / (STATISTICS.length - 1)
  const axisX = (index: number): number => LEFT + index * step
  const spotWidth = Math.min(92, step * 0.68)
  const ribbons = buildRibbons((axis, value) => ({ x: axisX(axis), y: ratioY(value) }), state, false)
  const field = {
    axes: STATISTICS.length,
    first: LEFT,
    last: LEFT + span,
    ribbons: ribbons.map(ribbon => ribbon.mids),
    vertical: false
  }

  return h('div', { class: 'sb-stage' }, [
    renderPillarRail(state, axisX, actions),
    h(
      'svg',
      {
        'aria-label': 'Seven normed statistics, each over its norm, as one ribbon per flock size',
        class: 'sb-svg',
        role: 'img',
        style: 'cursor: crosshair',
        viewBox: `0 0 ${state.width} ${HEIGHT}`,
        ...stageListeners(field, { height: HEIGHT, width: state.width }, actions)
      },
      [
        h('rect', {
          'aria-hidden': 'true',
          class: 'sb-spotlight',
          fill: 'var(--th-lead)',
          'fill-opacity': 0.09,
          height: 298,
          rx: 10,
          stroke: 'var(--th-lead)',
          'stroke-opacity': 0.22,
          'stroke-width': 1,
          width: spotWidth,
          x: axisX(state.springAxis) - spotWidth / 2,
          y: 11
        }),
        ...renderGridlines(state.width, axisX),
        renderAxes(state.activeAxis, axisX),
        renderRibbons(ribbons, state, false, WEIGHT),
        renderReticle(state.capture, LEFT - 4, state.width - RIGHT + 4)
      ]
    )
  ])
}
