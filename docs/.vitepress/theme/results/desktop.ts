import { type VNode, h } from 'vue'

import { type Coord, bandPath, sampleCurveY, smoothPath } from '../../lib/results/ribbons.ts'
import {
  PILLAR_LABELS,
  RATIOS,
  RATIO_TICKS,
  SERIES_SWATCHES,
  SIZES,
  STATISTICS,
  counted,
  logOf,
  normBandBounds,
  ratio,
  signed,
  within
} from '../../lib/results/still-air.ts'
import type { Reticle, StageActions, StageState } from './types.ts'
import { handleTabKey }                           from './types.ts'

interface RibbonGeometry {
  fixedMids : Coord[] | null
  lowers    : Coord[]
  mids      : Coord[]
  uppers    : Coord[]
}

const LEFT   = 62
const RIGHT  = 34
const HEIGHT = 336
const yScale = logOf(RATIOS, [302, 18])
const ratioY = (value: number): number => yScale(within(value, RATIOS))

const buildRibbons = (axisX: (i: number) => number, scrollOffset: number, fixedOn: boolean): RibbonGeometry[] =>
  SIZES.map((_, sIdx) => {
    const depth = scrollOffset * ((sIdx - 2.5) * 1.15)
    return {
      fixedMids : fixedOn
        ? STATISTICS.map((stat, aIdx) => ({ x: axisX(aIdx), y: ratioY(stat.fixed[sIdx]!.mean ?? 1) + depth }))
        : null,
      lowers : STATISTICS.map((stat, aIdx) => {
        const pt = stat.over[sIdx]!
        return { x: axisX(aIdx), y: ratioY(Math.max(RATIOS[0], (pt.mean ?? 1) - (pt.error ?? 0))) + depth }
      }),
      mids   : STATISTICS.map((stat, aIdx) => ({ x: axisX(aIdx), y: ratioY(stat.over[sIdx]!.mean ?? 1) + depth })),
      uppers : STATISTICS.map((stat, aIdx) => {
        const pt = stat.over[sIdx]!
        return { x: axisX(aIdx), y: ratioY((pt.mean ?? 1) + (pt.error ?? 0)) + depth }
      })
    }
  })

const renderPillarRail = (state: StageState, axisX: (i: number) => number, actions: StageActions): VNode =>
  h('div', { 'aria-label': 'Metric pillars', 'class': 'sb-pillar-rail', 'role': 'tablist' }, STATISTICS.map((stat, index) => {
    const [line1, line2] = PILLAR_LABELS[stat.key] ?? [stat.name, '']
    return h('button', {
      'aria-selected' : String(state.activeAxis === index),
      'class'         : 'sb-pillar-tab',
      'onClick'       : () => actions.onAxisChange(index),
      'onFocus'       : () => actions.onAxisChange(index),
      'onKeydown'     : (event: KeyboardEvent) => handleTabKey(event, index, actions.onAxisChange),
      'onMouseenter'  : () => actions.onAxisChange(index),
      'role'          : 'tab',
      'style'         : `--sb-ax-left: ${(axisX(index) / state.width * 100).toFixed(3)}%`,
      'type'          : 'button'
    }, [h('span', line1), h('span', line2)])
  }))

const renderGridlines = (width: number, axisX: (i: number) => number): VNode[] => {
  const normY = ratioY(1)
  return [
    h('g', { 'aria-hidden': 'true' }, RATIO_TICKS.map(tick => {
      const y      = ratioY(tick)
      const isNorm = tick === 1
      return h('g', [
        h('line', {
          'stroke'           : isNorm ? 'var(--th-lead)' : 'var(--vp-c-divider)',
          'stroke-dasharray' : isNorm ? '6 4' : undefined,
          'stroke-opacity'   : isNorm ? 0.9 : 0.7,
          'stroke-width'     : isNorm ? 1.6 : 1,
          'x1'               : 52,
          'x2'               : width - RIGHT + 10,
          'y1'               : y,
          'y2'               : y
        }),
        h('text', {
          'fill'        : isNorm ? 'var(--vp-c-text-1)' : 'var(--vp-c-text-2)',
          'font-family' : 'var(--vp-font-family-mono)',
          'font-size'   : isNorm ? 11 : 10,
          'font-weight' : isNorm ? 600 : 400,
          'text-anchor' : 'end',
          'x'           : 46,
          'y'           : y + 3.5
        }, isNorm ? '1×' : `${tick}×`)
      ])
    })),
    h('g', { 'aria-hidden': 'true' }, [
      h('rect', {
        fill   : 'var(--vp-c-bg-soft)',
        height : 16,
        rx     : 4,
        width  : 136,
        x      : (axisX(3) + axisX(4)) / 2 - 68,
        y      : normY - 8
      }),
      h('text', {
        'fill'           : 'var(--th-lead)',
        'font-family'    : 'var(--vp-font-family-mono)',
        'font-size'      : 9,
        'font-weight'    : 600,
        'letter-spacing' : '0.1em',
        'text-anchor'    : 'middle',
        'x'              : (axisX(3) + axisX(4)) / 2,
        'y'              : normY + 3
      }, '1.00× STARLING NORM')
    ])
  ]
}

const renderAxes = (activeAxis: number, axisX: (i: number) => number): VNode =>
  h('g', STATISTICS.map((stat, index) => {
    const x        = axisX(index)
    const isActive = activeAxis === index
    const bounds   = normBandBounds(stat)
    const bandRect = bounds === null ? null : h('rect', {
      'fill'         : 'var(--vp-c-text-1)',
      'fill-opacity' : isActive ? 0.16 : 0.08,
      'height'       : Math.max(2, ratioY(bounds[0]) - ratioY(bounds[1])),
      'rx'           : 4,
      'width'        : 16,
      'x'            : x - 8,
      'y'            : ratioY(bounds[1])
    })
    return h('g', [
      bandRect,
      h('line', {
        'stroke'         : isActive ? 'var(--vp-c-text-1)' : 'var(--vp-c-divider)',
        'stroke-opacity' : isActive ? 0.65 : 0.85,
        'stroke-width'   : isActive ? 1.5 : 1,
        'x1'             : x,
        'x2'             : x,
        'y1'             : 14,
        'y2'             : 306
      }),
      h('text', {
        'fill'        : isActive ? 'var(--vp-c-text-1)' : 'var(--vp-c-text-2)',
        'font-family' : 'var(--vp-font-family-mono)',
        'font-size'   : 9.2,
        'font-weight' : isActive ? 600 : 400,
        'text-anchor' : 'middle',
        'x'           : x,
        'y'           : 326
      }, `β ${signed(stat.slope.slope)}`)
    ])
  }))

const renderRibbons = (ribbons: RibbonGeometry[], state: StageState): VNode =>
  h('g', SIZES.map((_, sIdx) => {
    const color    = SERIES_SWATCHES[sIdx]!
    const isActive = state.activeSize === sIdx
    const isDim    = state.activeSize !== null && state.activeSize !== sIdx
    const geom     = ribbons[sIdx]!
    return h('g', { class: 'sb-ribbon-group', opacity: isDim ? 0.14 : 1 }, [
      h('path', {
        'class'        : 'sb-ribbon-band',
        'd'            : bandPath(geom.uppers, geom.lowers, false),
        'fill'         : color,
        'fill-opacity' : isActive ? 0.3 : 0.12
      }),
      geom.fixedMids && h('path', {
        'd'                : smoothPath(geom.fixedMids, false),
        'fill'             : 'none',
        'stroke'           : color,
        'stroke-dasharray' : '5 4',
        'stroke-opacity'   : 0.85,
        'stroke-width'     : isActive ? 2 : 1.3
      }),
      isActive && h('path', {
        'd'              : smoothPath(geom.mids, false),
        'fill'           : 'none',
        'stroke'         : color,
        'stroke-linecap' : 'round',
        'stroke-opacity' : 0.25,
        'stroke-width'   : 8
      }),
      h('path', {
        'class'          : 'sb-ribbon-stroke',
        'd'              : smoothPath(geom.mids, false),
        'fill'           : 'none',
        'stroke'         : color,
        'stroke-linecap' : 'round',
        'stroke-width'   : isActive ? 3.3 : 2.1
      }),
      ...geom.mids.map((pt, aIdx) => h('circle', {
        'class'        : 'sb-node',
        'cx'           : pt.x,
        'cy'           : pt.y,
        'fill'         : state.activeAxis === aIdx || isActive ? color : 'var(--vp-c-bg-soft)',
        'r'            : isActive ? 5 : state.activeAxis === aIdx ? 4.3 : 3,
        'stroke'       : color,
        'stroke-width' : 1.8
      }))
    ])
  }))

const renderReticle = (reticle: Reticle, activeAxis: number, width: number): VNode | null => {
  if (!reticle.active) return null
  const mean  = STATISTICS[activeAxis]!.over[reticle.sIdx]!.mean
  const label = `${counted(SIZES[reticle.sIdx]!)} · ${mean === null ? '—' : `${ratio(mean)}×`}`
  const pillW = Math.max(106, label.length * 6.4 + 16)
  const pillX = Math.min(width - RIGHT - pillW / 2 + 4, Math.max(LEFT + pillW / 2 - 4, reticle.x))
  const pillY = reticle.y > 52 ? reticle.y - 30 : reticle.y + 14
  const color = SERIES_SWATCHES[reticle.sIdx]!
  return h('g', { 'aria-hidden': 'true', 'class': 'sb-reticle', 'style': 'pointer-events: none' }, [
    h('circle', { 'cx': reticle.x, 'cy': reticle.y, 'fill': color, 'fill-opacity': 0.24, 'r': 11 }),
    h('circle', { 'cx': reticle.x, 'cy': reticle.y, 'fill': color, 'r': 4.8, 'stroke': 'var(--vp-c-bg)', 'stroke-width': 2 }),
    h('rect', { 'fill': 'var(--vp-c-bg)', 'height': 20, 'rx': 6, 'stroke': color, 'stroke-width': 1.3, 'width': pillW, 'x': pillX - pillW / 2, 'y': pillY }),
    h('text', {
      'fill'        : 'var(--vp-c-text-1)',
      'font-family' : 'var(--vp-font-family-mono)',
      'font-size'   : 9.4,
      'font-weight' : 600,
      'text-anchor' : 'middle',
      'x'           : pillX,
      'y'           : pillY + 13.3
    }, label)
  ])
}

const makePointerHandler = (width: number, span: number, ribbons: RibbonGeometry[], actions: StageActions) =>
  (event: PointerEvent): void => {
    const svg = event.currentTarget as SVGSVGElement | null
    if (!svg) return
    const rect = svg.getBoundingClientRect()
    if (rect.width <= 0 || rect.height <= 0) return
    const svgX        = (event.clientX - rect.left) / rect.width * width
    const svgY        = (event.clientY - rect.top) / rect.height * HEIGHT
    const clampedX    = Math.min(width - RIGHT, Math.max(LEFT, svgX))
    const nearestAxis = Math.round(Math.min(STATISTICS.length - 1, Math.max(0, (clampedX - LEFT) / span * (STATISTICS.length - 1))))
    let closest: number | null = null
    let bestDist               = 24
    let snapY                  = svgY
    for (let sIdx = 0; sIdx < ribbons.length; sIdx += 1) {
      const yAt  = sampleCurveY(ribbons[sIdx]!.mids, clampedX)
      const dist = Math.abs(svgY - yAt)
      if (dist < bestDist) {
        bestDist = dist
        closest  = sIdx
        snapY    = yAt
      }
    }
    const nextReticle: Reticle = closest === null
      ? { active: false, sIdx: 0, x: clampedX, y: svgY }
      : { active: true, sIdx: closest, x: clampedX, y: snapY }
    actions.onPointerMove(nextReticle, closest, nearestAxis)
  }

/**
 * Renders the desktop horizontal seven-pillar stage with spring column
 * spotlight, magnetic 2D ribbon proximity capture, and scroll-layer depth.
 */
export const renderDesktopStage = (state: StageState, actions: StageActions): VNode => {
  const span    = Math.max(240, state.width - LEFT - RIGHT)
  const step    = span / (STATISTICS.length - 1)
  const axisX   = (index: number): number => LEFT + index / (STATISTICS.length - 1) * span
  const spotW   = Math.min(92, step * 0.68)
  const ribbons = buildRibbons(axisX, state.scrollOffset, state.fixedOn)

  return h('div', { class: 'sb-stage' }, [
    renderPillarRail(state, axisX, actions),
    h('svg', {
      'aria-label'     : 'Integrated axis-pillar parallel ribbons across seven starling-norm metrics',
      'class'          : 'sb-svg',
      'onClick'        : actions.onStageClick,
      'onPointerleave' : actions.onPointerLeave,
      'onPointermove'  : makePointerHandler(state.width, span, ribbons, actions),
      'role'           : 'img',
      'style'          : 'cursor: crosshair',
      'viewBox'        : `0 0 ${state.width} ${HEIGHT}`
    }, [
      h('rect', {
        'aria-hidden'    : 'true',
        'fill'           : 'var(--th-lead)',
        'fill-opacity'   : 0.09,
        'height'         : 298,
        'rx'             : 10,
        'stroke'         : 'var(--th-lead)',
        'stroke-opacity' : 0.22,
        'stroke-width'   : 1,
        'width'          : spotW,
        'x'              : axisX(state.springAxis) - spotW / 2,
        'y'              : 11
      }),
      ...renderGridlines(state.width, axisX),
      renderAxes(state.activeAxis, axisX),
      renderRibbons(ribbons, state),
      renderReticle(state.reticle, state.activeAxis, state.width)
    ])
  ])
}
