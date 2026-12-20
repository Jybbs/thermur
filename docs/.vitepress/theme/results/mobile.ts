import { type VNode, h } from 'vue'

import { bandPath, smoothPath } from '../../lib/results/ribbons.ts'
import {
  MOBILE_LABELS,
  RATIOS,
  RATIO_TICKS,
  SERIES_SWATCHES,
  SIZES,
  STATISTICS,
  logOf,
  normBandBounds,
  within
} from '../../lib/results/still-air.ts'
import type { StageActions, StageState } from './types.ts'
import { handleTabKey }                  from './types.ts'

const LEFT       = 104
const RIGHT      = 16
const HEIGHT     = 442
const ROW_STEP   = 386 / (STATISTICS.length - 1)
const LABEL_SET  = new Set([0.1, 1, 10])
const axisY      = (index: number): number => 34 + index * ROW_STEP

const renderMobileGrid = (ratioX: (value: number) => number): VNode =>
  h('g', { 'aria-hidden': 'true' }, RATIO_TICKS.map(tick => {
    const x      = ratioX(tick)
    const isNorm = tick === 1
    return h('g', [
      h('line', {
        'stroke'           : isNorm ? 'var(--th-lead)' : 'var(--vp-c-divider)',
        'stroke-dasharray' : isNorm ? '5 3' : undefined,
        'stroke-opacity'   : isNorm ? 0.9 : 0.65,
        'stroke-width'     : isNorm ? 1.5 : 1,
        'x1'               : x,
        'x2'               : x,
        'y1'               : 22,
        'y2'               : 428
      }),
      LABEL_SET.has(tick) && h('text', {
        'fill'           : isNorm ? 'var(--vp-c-text-1)' : 'var(--vp-c-text-2)',
        'font-family'    : 'var(--vp-font-family-mono)',
        'font-size'      : 9.5,
        'font-weight'    : isNorm ? 600 : 400,
        'letter-spacing' : isNorm ? '0.1em' : undefined,
        'text-anchor'    : tick === 0.1 ? 'start' : tick === 10 ? 'end' : 'middle',
        'x'              : x,
        'y'              : 16
      }, isNorm ? '1× NORM' : `${tick}×`)
    ])
  }))

const renderMobileAxes = (state: StageState, ratioX: (value: number) => number): VNode =>
  h('g', STATISTICS.map((stat, index) => {
    const y        = axisY(index)
    const isActive = state.activeAxis === index
    const bounds   = normBandBounds(stat)
    const bandRect = bounds === null ? null : h('rect', {
      'fill'         : 'var(--vp-c-text-1)',
      'fill-opacity' : isActive ? 0.15 : 0.08,
      'height'       : 14,
      'rx'           : 3,
      'width'        : Math.max(2, ratioX(bounds[1]) - ratioX(bounds[0])),
      'x'            : ratioX(bounds[0]),
      'y'            : y - 7
    })
    return h('g', [
      bandRect,
      h('line', {
        'stroke'         : isActive ? 'var(--th-lead)' : 'var(--vp-c-divider)',
        'stroke-opacity' : 0.85,
        'stroke-width'   : isActive ? 1.5 : 1,
        'x1'             : 100,
        'x2'             : state.width - RIGHT,
        'y1'             : y,
        'y2'             : y
      })
    ])
  }))

const renderMobileRibbons = (state: StageState, ratioX: (value: number) => number): VNode =>
  h('g', SIZES.map((_, sIdx) => {
    const color    = SERIES_SWATCHES[sIdx]!
    const isActive = state.activeSize === sIdx
    const isDim    = state.activeSize !== null && state.activeSize !== sIdx
    const mids     = STATISTICS.map((stat, aIdx) => ({ x: ratioX(stat.over[sIdx]!.mean ?? 1), y: axisY(aIdx) }))
    const uppers   = STATISTICS.map((stat, aIdx) => ({
      x : ratioX((stat.over[sIdx]!.mean ?? 1) + (stat.over[sIdx]!.error ?? 0)),
      y : axisY(aIdx)
    }))
    const lowers   = STATISTICS.map((stat, aIdx) => ({
      x : ratioX(Math.max(RATIOS[0], (stat.over[sIdx]!.mean ?? 1) - (stat.over[sIdx]!.error ?? 0))),
      y : axisY(aIdx)
    }))
    const fixedMids = state.fixedOn
      ? STATISTICS.map((stat, aIdx) => ({ x: ratioX(stat.fixed[sIdx]!.mean ?? 1), y: axisY(aIdx) }))
      : null
    return h('g', { class: 'sb-ribbon-group', opacity: isDim ? 0.15 : 1 }, [
      h('path', { 'd': bandPath(uppers, lowers, true), 'fill': color, 'fill-opacity': isActive ? 0.28 : 0.12 }),
      fixedMids && h('path', {
        'd'                : smoothPath(fixedMids, true),
        'fill'             : 'none',
        'stroke'           : color,
        'stroke-dasharray' : '4 3',
        'stroke-width'     : 1.3
      }),
      h('path', {
        'd'              : smoothPath(mids, true),
        'fill'           : 'none',
        'stroke'         : color,
        'stroke-linecap' : 'round',
        'stroke-width'   : isActive ? 2.8 : 1.9
      }),
      ...mids.map((pt, aIdx) => h('circle', {
        'cx'           : pt.x,
        'cy'           : pt.y,
        'fill'         : state.activeAxis === aIdx || isActive ? color : 'var(--vp-c-bg-soft)',
        'r'            : isActive ? 4.2 : state.activeAxis === aIdx ? 3.6 : 2.6,
        'stroke'       : color,
        'stroke-width' : 1.6
      }))
    ])
  }))

const renderMobileTabs = (activeAxis: number, onAxisChange: (index: number) => void): VNode =>
  h('div', { 'aria-label': 'Metric pillars', 'role': 'tablist' }, STATISTICS.map((stat, index) =>
    h('button', {
      'aria-selected' : String(activeAxis === index),
      'class'         : 'sb-m-tab',
      'onClick'       : () => onAxisChange(index),
      'onFocus'       : () => onAxisChange(index),
      'onKeydown'     : (event: KeyboardEvent) => handleTabKey(event, index, onAxisChange),
      'role'          : 'tab',
      'style'         : `--sb-ax-top: ${(axisY(index) / HEIGHT * 100).toFixed(2)}%`,
      'type'          : 'button'
    }, MOBILE_LABELS[stat.key] ?? stat.name)))

/**
 * Renders the rotated vertical stage used below 620 px container width.
 */
export const renderMobileStage = (state: StageState, actions: StageActions): VNode => {
  const xScale = logOf(RATIOS, [LEFT, state.width - RIGHT])
  const ratioX = (value: number): number => xScale(within(value, RATIOS))

  return h('div', { class: 'sb-mobile-stage' }, [
    renderMobileTabs(state.activeAxis, actions.onAxisChange),
    h('svg', {
      'aria-label' : 'Concurrent vertical ribbons across seven integrated metric axes',
      'class'      : 'sb-svg',
      'role'       : 'img',
      'viewBox'    : `0 0 ${state.width} ${HEIGHT}`
    }, [
      h('rect', {
        'aria-hidden'    : 'true',
        'fill'           : 'var(--th-lead)',
        'fill-opacity'   : 0.1,
        'height'         : 30,
        'rx'             : 8,
        'stroke'         : 'var(--th-lead)',
        'stroke-opacity' : 0.24,
        'stroke-width'   : 1,
        'width'          : state.width - LEFT - RIGHT + 8,
        'x'              : 100,
        'y'              : axisY(state.springAxis) - 15
      }),
      renderMobileGrid(ratioX),
      renderMobileAxes(state, ratioX),
      renderMobileRibbons(state, ratioX),
      h('g', STATISTICS.map((_, index) => h('rect', {
        fill         : 'transparent',
        height       : ROW_STEP * 0.85,
        onClick      : () => actions.onAxisChange(index),
        onMouseenter : () => actions.onAxisChange(index),
        style        : 'cursor: crosshair',
        width        : state.width - LEFT,
        x            : LEFT,
        y            : axisY(index) - ROW_STEP * 0.42
      })))
    ])
  ])
}
