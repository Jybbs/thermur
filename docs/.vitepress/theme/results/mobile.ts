import { type VNode, h } from 'vue'

import { RATIOS, RATIO_TICKS, STATISTICS, logOf, normBandBounds, signed, within } from '../../lib/results/still-air.ts'
import { type Weight, buildRibbons, renderReticle, renderRibbons, stageListeners } from './plot.ts'
import type { StageActions, StageState } from './types.ts'
import { handleTabKey } from './types.ts'

const LEFT = 104
const RIGHT = 16
const HEIGHT = 442
const ROW_STEP = 386 / (STATISTICS.length - 1)
const WEIGHT: Weight = { node: { active: 4.2, axis: 3.6, idle: 2.6 }, stroke: { active: 2.8, idle: 1.9 } }
const LABELED = new Set([0.1, 1, 10])
const axisY = (index: number): number => 34 + index * ROW_STEP

const renderMobileGrid = (ratioX: (value: number) => number): VNode =>
  h(
    'g',
    { 'aria-hidden': 'true' },
    RATIO_TICKS.map(tick => {
      const x = ratioX(tick)
      const isNorm = tick === 1
      return h('g', [
        h('line', {
          stroke: isNorm ? 'var(--th-lead)' : 'var(--vp-c-divider)',
          'stroke-dasharray': isNorm ? '5 3' : undefined,
          'stroke-opacity': isNorm ? 0.9 : 0.65,
          'stroke-width': isNorm ? 1.5 : 1,
          x1: x,
          x2: x,
          y1: 22,
          y2: 428
        }),
        LABELED.has(tick) &&
          h(
            'text',
            {
              fill: isNorm ? 'var(--vp-c-text-1)' : 'var(--vp-c-text-2)',
              'font-family': 'var(--vp-font-family-mono)',
              'font-size': isNorm ? 9 : 9.5,
              'font-weight': isNorm ? 600 : 400,
              'text-anchor': tick === 0.1 ? 'start' : tick === 10 ? 'end' : 'middle',
              x,
              y: 14
            },
            isNorm ? '1.00× STARLING NORM' : `${tick}×`
          )
      ])
    })
  )

const renderMobileAxes = (state: StageState, ratioX: (value: number) => number): VNode =>
  h(
    'g',
    STATISTICS.map((stat, index) => {
      const y = axisY(index)
      const isActive = state.activeAxis === index
      const bounds = normBandBounds(stat)
      const bandRect =
        bounds === null
          ? null
          : h('rect', {
              class: 'sb-norm-band',
              fill: 'var(--vp-c-text-1)',
              'fill-opacity': isActive ? 0.15 : 0.08,
              height: 14,
              rx: 3,
              width: Math.max(2, ratioX(bounds[1]) - ratioX(bounds[0])),
              x: ratioX(bounds[0]),
              y: y - 7
            })
      return h('g', [
        bandRect,
        h('line', {
          stroke: isActive ? 'var(--th-lead)' : 'var(--vp-c-divider)',
          'stroke-opacity': 0.85,
          'stroke-width': isActive ? 1.5 : 1,
          x1: 100,
          x2: state.width - RIGHT,
          y1: y,
          y2: y
        })
      ])
    })
  )

const renderMobileTabs = (state: StageState, onAxisChange: (index: number) => void): VNode =>
  h(
    'div',
    { 'aria-label': 'Metric pillars', 'aria-orientation': 'vertical', role: 'tablist' },
    STATISTICS.map((stat, index) =>
      h(
        'button',
        {
          'aria-controls': state.panel,
          'aria-label': stat.name,
          'aria-selected': String(state.activeAxis === index),
          class: 'sb-m-tab',
          onClick: () => onAxisChange(index),
          onFocus: () => onAxisChange(index),
          onKeydown: (event: KeyboardEvent) => handleTabKey(event, index, true, onAxisChange),
          role: 'tab',
          style: `--sb-ax-top: ${((axisY(index) / HEIGHT) * 100).toFixed(2)}%`,
          tabindex: state.activeAxis === index ? 0 : -1,
          type: 'button'
        },
        [
          h('span', stat.short),
          h('span', { class: 'sb-m-slope' }, [h('span', { class: 'sb-sym' }, 'β'), ` ${signed(stat.slope.slope)}`])
        ]
      )
    )
  )

/**
 * Renders the rotated vertical stage used below 620 px container width, with
 * the desktop stage's ribbons, capture, and depth turned a quarter.
 */
export const renderMobileStage = (state: StageState, actions: StageActions): VNode => {
  const xScale = logOf(RATIOS, [LEFT, state.width - RIGHT])
  const ratioX = (value: number): number => xScale(within(value, RATIOS))
  const ribbons = buildRibbons((axis, value) => ({ x: ratioX(value), y: axisY(axis) }), state, true)
  const field = {
    axes: STATISTICS.length,
    first: axisY(0),
    last: axisY(STATISTICS.length - 1),
    ribbons: ribbons.map(ribbon => ribbon.mids),
    vertical: true
  }

  return h('div', { class: 'sb-mobile-stage' }, [
    renderMobileTabs(state, actions.onAxisChange),
    h(
      'svg',
      {
        'aria-label': 'Seven normed statistics, each over its norm, as one ribbon per flock size',
        class: 'sb-svg',
        role: 'img',
        viewBox: `0 0 ${state.width} ${HEIGHT}`,
        ...stageListeners(field, { height: HEIGHT, width: state.width }, actions)
      },
      [
        h('rect', {
          'aria-hidden': 'true',
          class: 'sb-spotlight',
          fill: 'var(--th-lead)',
          'fill-opacity': 0.1,
          height: 30,
          rx: 8,
          stroke: 'var(--th-lead)',
          'stroke-opacity': 0.24,
          'stroke-width': 1,
          width: state.width - LEFT - RIGHT + 8,
          x: 100,
          y: axisY(state.springAxis) - 15
        }),
        renderMobileGrid(ratioX),
        renderMobileAxes(state, ratioX),
        renderRibbons(ribbons, state, true, WEIGHT),
        renderReticle(state.capture, LEFT - 4, state.width - 4)
      ]
    )
  ])
}
