import { type VNode, h } from 'vue'

import { type PulseSample, peakShare } from '../lib/escape/data.ts'
import { DRONE_COUNT, DURATION_S, SPEEDS, type SpeedRecord, metricsFor, printed } from '../lib/escape/sweep.ts'
import { birdIcon } from './escape-marks.ts'

/**
 * Props for rendering the scrubbed wave-pulse seismograph band.
 */
export interface PulseBandProps {
  onKey: (event: KeyboardEvent) => void
  onLeave: () => void
  onScrub: (element: HTMLElement, clientX: number, commit: boolean) => void
  profile: readonly PulseSample[]
  pulse: { active: number; pct: number; t: number } | null
  spec: SpeedRecord
  time: number
}

/**
 * Time ticks along the scrubbed wave-pulse seismograph, in seconds.
 */
const PULSE_TICKS = Array.from({ length: 7 }, (_, tick) => Math.round((tick * DURATION_S) / 6))
/**
 * The share of the flock the top of the seismograph stands for, the largest at
 * any speed, or one drone's where no drone is ever alarmed or firing.
 */
const pulseScale = Math.max(peakShare(), 1 / DRONE_COUNT)

/**
 * Horizontal SVG position for speed index `index` on the 220 px sparkline.
 */
const sparkX = (index: number): number => 8 + (index / (SPEEDS.length - 1)) * 204

/**
 * Renders a compact comparison sparkline across every approach speed.
 */
function miniSparkSvg(
  fireVals: readonly number[],
  ctrlVals: readonly number[],
  bounds: readonly [number, number],
  activeIdx: number,
  label: string
): VNode {
  const [min, max] = bounds
  const yOf = (value: number) => 5 + (1 - (value - min) / (max - min)) * 24
  const pathOf = (vals: readonly number[]) =>
    vals
      .map((value, index) => `${index === 0 ? 'M' : 'L'}${sparkX(index).toFixed(1)},${yOf(value).toFixed(1)}`)
      .join(' ')
  const ax = sparkX(activeIdx).toFixed(1)
  return h('svg', { 'aria-label': label, class: 'escape-spark', viewBox: '0 0 220 34' }, [
    h('line', { opacity: 0.45, stroke: 'var(--vp-c-divider)', 'stroke-width': 1, x1: 8, x2: 212, y1: 29, y2: 29 }),
    h('path', {
      d: pathOf(ctrlVals),
      fill: 'none',
      opacity: 0.85,
      stroke: 'var(--escape-ctrl-mark)',
      'stroke-dasharray': '3 3',
      'stroke-width': 1.4
    }),
    h('path', { d: pathOf(fireVals), fill: 'none', stroke: 'var(--escape-vir-mark)', 'stroke-width': 2 }),
    h('circle', {
      cx: ax,
      cy: yOf(ctrlVals[activeIdx]!).toFixed(1),
      fill: 'var(--vp-c-bg)',
      r: 2.8,
      stroke: 'var(--escape-ctrl-mark)',
      'stroke-width': 1.4
    }),
    h('circle', { cx: ax, cy: yOf(fireVals[activeIdx]!).toFixed(1), fill: 'var(--escape-vir-mark)', r: 3.6 })
  ])
}

/**
 * Renders the firing-wave seismograph of `profile` with a playhead at `time`.
 */
function pulsePlot(profile: readonly PulseSample[], time: number): VNode {
  const lineD = profile
    .map((point, index) => {
      const x = (point.t / DURATION_S) * 800
      const y = 31 - (point.v / pulseScale) * 27
      return `${index === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`
    })
    .join(' ')
  const areaD = `${lineD} L800,31 L0,31 Z`
  const playX = ((time / DURATION_S) * 800).toFixed(1)
  const rule = { 'stroke-width': 1.8, 'vector-effect': 'non-scaling-stroke' }

  return h(
    'svg',
    { 'aria-hidden': 'true', class: 'escape-pulse-svg', preserveAspectRatio: 'none', viewBox: '0 0 800 34' },
    [
      h('line', { ...rule, stroke: 'var(--vp-c-divider)', 'stroke-width': 1, x1: 0, x2: 800, y1: 31, y2: 31 }),
      h('path', { d: areaD, fill: 'var(--escape-vir-mark)', opacity: 0.2 }),
      h('path', { ...rule, d: lineD, fill: 'none', stroke: 'var(--escape-vir-mark)' }),
      h('line', { ...rule, stroke: 'var(--vp-c-text-1)', x1: playX, x2: playX, y1: 1, y2: 31 })
    ]
  )
}

/**
 * Renders the scrubbable slider over the seismograph, with its hover readout.
 */
function pulseSlider(props: PulseBandProps): VNode {
  const { onKey, onLeave, onScrub, profile, pulse, time } = props
  return h(
    'div',
    {
      'aria-label': 'Scrub flight time',
      'aria-valuemax': DURATION_S,
      'aria-valuemin': 0,
      'aria-valuenow': Number(time.toFixed(1)),
      'aria-valuetext': `${time.toFixed(1)} seconds`,
      class: 'escape-pulse-hit',
      onClick: (event: MouseEvent) => onScrub(event.currentTarget as HTMLElement, event.clientX, true),
      onKeydown: onKey,
      onMouseleave: onLeave,
      onMousemove: (event: MouseEvent) => onScrub(event.currentTarget as HTMLElement, event.clientX, false),
      role: 'slider',
      tabindex: 0
    },
    [
      pulse !== null &&
        h(
          'div',
          { class: 'escape-pulse-tip', style: { left: `${pulse.pct}%` } },
          `T ${pulse.t.toFixed(1)}S · ${pulse.active} ACTIVE`
        ),
      pulsePlot(profile, time)
    ]
  )
}

/**
 * Renders the uppercase mono header bar, approach-speed pills, and play/pause
 * toggle.
 */
export function renderHeader(
  speed: number,
  playing: boolean,
  onSelectSpeed: (speed: number) => void,
  onTogglePlay: () => void
): VNode {
  return h('div', { class: 'escape-top' }, [
    h('div', { class: 'escape-brand' }, [
      birdIcon('var(--escape-vir-mark)', false, 16),
      h('span', { class: 'escape-title' }, 'FIRE ESCAPE · ELEVATION')
    ]),
    h('div', { class: 'escape-controls' }, [
      h(
        'div',
        { 'aria-label': 'Approach speed', class: 'escape-speeds', role: 'group' },
        SPEEDS.map(value =>
          h(
            'button',
            {
              'aria-pressed': String(speed === value),
              class: 'escape-pill',
              key: value,
              onClick: () => onSelectSpeed(value),
              type: 'button'
            },
            `${value} M/S`
          )
        )
      ),
      h(
        'button',
        {
          'aria-pressed': String(!playing),
          class: 'escape-btn',
          onClick: onTogglePlay,
          type: 'button'
        },
        playing ? 'PAUSE' : 'PLAY'
      )
    ])
  ])
}

/**
 * Renders the scrubbed firing-wave pulse seismograph band.
 */
export function renderPulseBand(props: PulseBandProps): VNode {
  const { spec, time } = props
  return h('div', { class: 'escape-pulse-band' }, [
    h('div', { class: 'escape-pulse-head' }, [
      h(
        'span',
        { class: 'escape-caps' },
        `FIRST PULSE ${printed(spec.front_speed_m_s.mean, 1)} M/S · ${printed(spec.firing_pulses.mean, 1)} PULSES`
      ),
      h('span', { class: 'escape-caps' }, `T ${time.toFixed(1)}S`)
    ]),
    pulseSlider(props),
    h(
      'div',
      { class: 'escape-pulse-ticks' },
      PULSE_TICKS.map(sec => h('span', { key: sec }, `${sec}S`))
    )
  ])
}

/**
 * Renders the three-column uppercase mono sparkline comparison strip.
 */
export function renderSparkStrip(
  spec: SpeedRecord,
  speedIdx: number,
  hoverCol: number | null,
  onSetCol: (index: number | null) => void
): VNode {
  return h(
    'div',
    { 'aria-label': 'Approach-speed summary sparklines', class: 'escape-strip' },
    metricsFor(spec).map((metric, idx) =>
      h(
        'button',
        {
          'aria-expanded': String(hoverCol === idx),
          class: 'escape-col',
          key: metric.label,
          onBlur: () => {
            if (hoverCol === idx) onSetCol(null)
          },
          onClick: () => onSetCol(hoverCol === idx ? null : idx),
          onFocus: () => onSetCol(idx),
          onMouseenter: () => onSetCol(idx),
          onMouseleave: () => {
            if (hoverCol === idx) onSetCol(null)
          },
          type: 'button'
        },
        [
          h('div', { class: 'escape-col-top' }, [
            h('span', { class: 'escape-caps' }, metric.label),
            h('span', { class: 'escape-delta' }, metric.delta)
          ]),
          h('div', { class: 'escape-col-main' }, [
            h('span', { class: 'escape-big' }, metric.fire),
            h('span', { class: 'escape-vs' }, metric.ctrl)
          ]),
          h('div', { class: 'escape-spark-wrap' }, [
            hoverCol === idx &&
              h('div', { class: 'escape-col-tip', role: 'tooltip' }, [
                h('span', { style: { color: 'var(--escape-vir-ink)' } }, 'SOLID FIRE'),
                h('span', { style: { color: 'var(--escape-ctrl-ink)' } }, 'DASHED CTRL'),
                h('span', metric.tip)
              ]),
            miniSparkSvg(metric.fireVals, metric.ctrlVals, metric.bounds, speedIdx, `${metric.label} across speeds`)
          ])
        ]
      )
    )
  )
}
