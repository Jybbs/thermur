import { type VNode, h } from 'vue'

import type { PulseSample, WaveFrame } from '../lib/escape/data.ts'
import type { LayerFocus }             from '../lib/escape/drawing.ts'
import {
  type ApproachSpeed,
  DRONE_COUNT,
  DURATION_S,
  SPEEDS,
  type SpeedRow,
  metricsFor
} from '../lib/escape/sweep.ts'

/**
 * Curved M-wing starling silhouette used for the title badge and legend marks.
 */
const BIRD_M_FILL = 'M1.0 9.4 C3.4 3.4 6.6 3.0 8.8 7.6 C10.4 3.4 13.6 2.8 16.4 6.2 C14.0 5.4 11.4 6.6 9.6 10.6 C7.6 7.0 4.6 6.4 1.0 9.4 Z'

/**
 * Curved M-wing soaring outline used for the thermal-only control mark.
 */
const BIRD_M_STROKE = 'M1.4 9.6 C3.8 3.6 6.8 3.4 8.8 7.8 C10.6 3.4 13.6 3.0 16.0 6.4'

/**
 * Time ticks along the scrubbed wave-pulse seismograph, in seconds.
 */
const PULSE_TICKS = [0, 5, 10, 15, 20, 26] as const

/**
 * Props for rendering the top-right `KEY` hover-legend popover.
 */
export interface KeyPopoverProps {
  focusLayer : LayerFocus
  frame      : WaveFrame
  keyOpen    : boolean
  onFocus    : (layer: LayerFocus) => void
  onHover    : (open: boolean) => void
  onPin      : () => void
  onToggle   : (layer: LayerFocus) => void
}

/**
 * Props for rendering the scrubbed wave-pulse seismograph band.
 */
export interface PulseBandProps {
  onKey   : (event: KeyboardEvent) => void
  onLeave : () => void
  onScrub : (element: HTMLElement, clientX: number, commit: boolean) => void
  profile : readonly PulseSample[]
  pulse   : { active: number, pct: number, t: number } | null
  spec    : SpeedRow
  time    : number
}

/**
 * Renders a filled or outlined M-wing bird badge in `color`.
 */
function birdIcon(color: string, outline = false, size = 15): VNode {
  const path = outline
    ? h('path', { d: BIRD_M_STROKE, fill: 'none', stroke: color, 'stroke-linecap': 'round', 'stroke-linejoin': 'round', 'stroke-width': 1.7 })
    : h('path', { d: BIRD_M_FILL, fill: color })
  return h('svg', { 'aria-hidden': 'true', height: Math.round(size * 0.82), viewBox: '0 0 18 14', width: size }, [path])
}

/**
 * Renders the concentric dashed updraft contour mark in `color`.
 */
function archIcon(color: string): VNode {
  return h('svg', { 'aria-hidden': 'true', height: 14, viewBox: '0 0 16 16', width: 14 }, [
    h('path', { d: 'M2 13 A11 11 0 0 1 13 2', fill: 'none', stroke: color, 'stroke-dasharray': '2.5 2', 'stroke-width': 1.4 }),
    h('path', { d: 'M2 13 A6.5 6.5 0 0 1 8.5 6.5', fill: 'none', opacity: 0.7, stroke: color, 'stroke-width': 1.2 })
  ])
}

/**
 * Horizontal SVG position for speed index `index` on the 220 px sparkline.
 */
const sparkX = (index: number): number => 8 + (index / (SPEEDS.length - 1)) * 204

/**
 * Renders a compact comparison sparkline across all five approach speeds.
 */
function miniSparkSvg(
  fireVals  : readonly number[],
  ctrlVals  : readonly number[],
  bounds    : readonly [number, number],
  activeIdx : number,
  label     : string
): VNode {
  const [min, max] = bounds
  const yOf        = (value: number) => 5 + (1 - (value - min) / (max - min)) * 24
  const pathOf     = (vals: readonly number[]) =>
    vals.map((value, index) => `${index === 0 ? 'M' : 'L'}${sparkX(index).toFixed(1)},${yOf(value).toFixed(1)}`).join(' ')
  const ax = sparkX(activeIdx).toFixed(1)
  return h('svg', { 'aria-label': label, 'class': 'escape-spark', 'viewBox': '0 0 220 34' }, [
    h('line', { opacity: 0.45, stroke: 'var(--vp-c-divider)', 'stroke-width': 1, x1: 8, x2: 212, y1: 29, y2: 29 }),
    h('path', { d: pathOf(ctrlVals), fill: 'none', opacity: 0.85, stroke: 'var(--escape-ctrl-mark)', 'stroke-dasharray': '3 3', 'stroke-width': 1.4 }),
    h('path', { d: pathOf(fireVals), fill: 'none', stroke: 'var(--escape-vir-mark)', 'stroke-width': 2 }),
    h('circle', { cx: ax, cy: yOf(ctrlVals[activeIdx]!).toFixed(1), fill: 'var(--vp-c-bg)', r: 2.8, stroke: 'var(--escape-ctrl-mark)', 'stroke-width': 1.4 }),
    h('circle', { cx: ax, cy: yOf(fireVals[activeIdx]!).toFixed(1), fill: 'var(--escape-vir-mark)', r: 3.6 })
  ])
}

/**
 * Renders the uppercase mono header bar, approach-speed pills, and play/pause
 * toggle.
 */
export function renderHeader(
  speed         : ApproachSpeed,
  playing       : boolean,
  onSelectSpeed : (speed: ApproachSpeed) => void,
  onTogglePlay  : () => void
): VNode {
  return h('div', { class: 'escape-top' }, [
    h('div', { class: 'escape-brand' }, [
      birdIcon('var(--escape-vir-mark)', false, 16),
      h('span', { class: 'escape-title' }, 'FIRE ESCAPE · ELEVATION')
    ]),
    h('div', { class: 'escape-controls' }, [
      h('div', { 'aria-label': 'Approach speed', 'class': 'escape-speeds', 'role': 'group' },
        SPEEDS.map(value => h('button', {
          'aria-pressed' : String(speed === value),
          'class'        : 'escape-pill',
          'key'          : value,
          'onClick'      : () => onSelectSpeed(value),
          'type'         : 'button'
        }, `${value.toFixed(value < 1 ? 1 : 0)} M/S`))
      ),
      h('button', {
        'aria-pressed' : String(!playing),
        'class'        : 'escape-btn',
        'onClick'      : onTogglePlay,
        'type'         : 'button'
      }, playing ? 'PAUSE' : 'PLAY')
    ])
  ])
}

/**
 * Renders the top-right clearance badge and `KEY` hover-legend popover.
 */
export function renderKeyHud(props: KeyPopoverProps): VNode {
  const { focusLayer, frame, keyOpen, onFocus, onHover, onPin, onToggle } = props
  const rows: readonly { icon: VNode, layer: LayerFocus, name: string, value: string }[] = [
    { icon: birdIcon('var(--escape-vir-mark)', false, 15), layer: 'fire', name: 'FIRE WAVE', value: `${frame.escapeCount}/${DRONE_COUNT}` },
    { icon: birdIcon('var(--vp-c-text-1)', false, 15), layer: 'fire', name: 'REST · ALERT', value: `${DRONE_COUNT - frame.escapeCount}/${DRONE_COUNT}` },
    { icon: birdIcon('var(--escape-ctrl-mark)', true, 15), layer: 'ctrl', name: 'THERMAL CTRL', value: `${frame.ctrlRadiusM}M` },
    { icon: archIcon('var(--escape-warm-mark)'), layer: 'updraft', name: 'UPDRAFT', value: '+2/6/12K' }
  ]
  return h('div', { class: 'escape-hud' }, [
    h('span', { class: 'escape-clear-tag' }, `${frame.fireRadiusM}M CLEAR`),
    h('div', {
      class        : 'escape-key-wrap',
      onFocusin    : () => onHover(true),
      onFocusout   : (event: FocusEvent) => {
        if (!(event.currentTarget as HTMLElement).contains(event.relatedTarget as Node | null)) onHover(false)
      },
      onMouseenter : () => onHover(true),
      onMouseleave : () => onHover(false)
    }, [
      h('button', {
        'aria-controls' : 'escape-key-popover',
        'aria-expanded' : String(keyOpen),
        'class'         : 'escape-key-btn',
        'onClick'       : onPin,
        'type'          : 'button'
      }, [
        h('span', { class: 'escape-key-glyphs' }, [
          birdIcon('var(--escape-vir-mark)', false, 12),
          birdIcon('var(--escape-ctrl-mark)', true, 12),
          archIcon('var(--escape-warm-mark)')
        ]),
        'KEY'
      ]),
      keyOpen && h('div', { 'aria-label': 'Flight key', 'class': 'escape-key-pop', 'id': 'escape-key-popover', 'role': 'region' },
        rows.map(row => h('button', {
          'class'        : 'escape-key-row',
          'data-active'  : String(focusLayer === row.layer),
          'key'          : row.name,
          'onClick'      : () => onToggle(row.layer),
          'onFocus'      : () => onFocus(row.layer),
          'onMouseenter' : () => onFocus(row.layer),
          'onMouseleave' : () => onFocus('all'),
          'type'         : 'button'
        }, [row.icon, h('span', { class: 'escape-key-name' }, row.name), h('span', { class: 'escape-key-val' }, row.value)]))
      )
    ])
  ])
}

/**
 * Renders the scrubbed firing-wave pulse seismograph band.
 */
export function renderPulseBand(props: PulseBandProps): VNode {
  const { onKey, onLeave, onScrub, profile, pulse, spec, time } = props
  const lineD = profile.map((point, index) => {
    const x = (point.t / DURATION_S) * 800
    const y = 31 - Math.min(1, point.v * 1.35) * 27
    return `${index === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`
  }).join(' ')
  const areaD = `${lineD} L800,31 L0,31 Z`
  const playX = ((time / DURATION_S) * 800).toFixed(1)

  return h('div', { class: 'escape-pulse-band' }, [
    h('div', { class: 'escape-pulse-head' }, [
      h('span', { class: 'escape-caps' }, `WAVE ${spec.waveSpeedMs.toFixed(1)} M/S · ${spec.pulses.toFixed(1)} PULSES`),
      h('span', { class: 'escape-caps' }, `T ${time.toFixed(1)}S · ${spec.waveDurationS.toFixed(1)}S DUR`)
    ]),
    h('div', {
      'aria-label'    : 'Scrub firing wave time',
      'aria-valuemax' : DURATION_S,
      'aria-valuemin' : 0,
      'aria-valuenow' : Number(time.toFixed(1)),
      'class'         : 'escape-pulse-hit',
      'onClick'       : (event: MouseEvent) => onScrub(event.currentTarget as HTMLElement, event.clientX, true),
      'onKeydown'     : onKey,
      'onMouseleave'  : onLeave,
      'onMousemove'   : (event: MouseEvent) => onScrub(event.currentTarget as HTMLElement, event.clientX, false),
      'role'          : 'slider',
      'tabindex'      : 0
    }, [
      pulse !== null && h('div', { class: 'escape-pulse-tip', style: { left: `${pulse.pct}%` } }, `T ${pulse.t.toFixed(1)}S · ${pulse.active} ACTIVE`),
      h('svg', { 'aria-hidden': 'true', 'class': 'escape-pulse-svg', 'preserveAspectRatio': 'none', 'viewBox': '0 0 800 34' }, [
        h('line', { stroke: 'var(--vp-c-divider)', 'stroke-width': 1, 'vector-effect': 'non-scaling-stroke', x1: 0, x2: 800, y1: 31, y2: 31 }),
        h('path', { d: areaD, fill: 'var(--escape-vir-mark)', opacity: 0.2 }),
        h('path', { d: lineD, fill: 'none', stroke: 'var(--escape-vir-mark)', 'stroke-width': 1.8, 'vector-effect': 'non-scaling-stroke' }),
        h('line', { stroke: 'var(--vp-c-text-1)', 'stroke-width': 1.8, 'vector-effect': 'non-scaling-stroke', x1: playX, x2: playX, y1: 1, y2: 31 })
      ])
    ]),
    h('div', { class: 'escape-pulse-ticks' }, PULSE_TICKS.map(sec => h('span', { key: sec }, `${sec}S`)))
  ])
}

/**
 * Renders the three-column uppercase mono sparkline comparison strip.
 */
export function renderSparkStrip(
  spec     : SpeedRow,
  speedIdx : number,
  hoverCol : number | null,
  onSetCol : (index: number | null) => void
): VNode {
  return h('div', { 'aria-label': 'Approach-speed summary sparklines', 'class': 'escape-strip' },
    metricsFor(spec).map((metric, idx) => h('button', {
      'aria-expanded' : String(hoverCol === idx),
      'class'         : 'escape-col',
      'key'           : metric.label,
      'onBlur'        : () => { if (hoverCol === idx) onSetCol(null) },
      'onClick'       : () => onSetCol(hoverCol === idx ? null : idx),
      'onFocus'       : () => onSetCol(idx),
      'onMouseenter'  : () => onSetCol(idx),
      'onMouseleave'  : () => { if (hoverCol === idx) onSetCol(null) },
      'type'          : 'button'
    }, [
      h('div', { class: 'escape-col-top' }, [
        h('span', { class: 'escape-caps' }, metric.label),
        h('span', { class: 'escape-delta' }, metric.delta)
      ]),
      h('div', { class: 'escape-col-main' }, [
        h('span', { class: 'escape-big' }, metric.fire),
        h('span', { class: 'escape-vs' }, metric.ctrl)
      ]),
      h('div', { class: 'escape-spark-wrap' }, [
        hoverCol === idx && h('div', { class: 'escape-col-tip', role: 'tooltip' }, [
          h('span', { style: { color: 'var(--escape-vir-ink)' } }, 'SOLID FIRE'),
          h('span', { style: { color: 'var(--escape-ctrl-ink)' } }, 'DASHED CTRL'),
          h('span', metric.tip)
        ]),
        miniSparkSvg(metric.fireVals, metric.ctrlVals, metric.bounds, speedIdx, `${metric.label} across speeds`)
      ])
    ]))
  )
}
