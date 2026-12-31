import { type VNode, h } from 'vue'

import { clamp } from '../lib/common.ts'
import { arc, point } from '../lib/lookout/dials.ts'

/**
 * One gauge of the bench: its accent, its name, the reading it shows, the
 * share of its scale where its red zone opens, left out where it has none, the
 * share the reading fills, left out where no value is read, and the unit set
 * beneath the reading.
 */
export interface Gauge {
  accent: string
  name: string
  text: string
  redline?: number
  share?: number
  unit?: string
}

/**
 * The short arc a response gauge draws: its center and radius in its drawing's
 * own units, and the degrees it opens at and spans.
 */
const BOW = { cx: 76, cy: 51, from: -150, r: 44, span: 120 } as const
/**
 * The dial's face: its center and radius in its drawing's own units, the
 * degrees it opens at and spans, and the ticks it carries, each fifth one
 * longer.
 */
const FACE = { cx: 58, cy: 59, from: -210, r: 51, span: 240, ticks: 20 } as const

/**
 * Names a gauge to assistive technology, a meter where a value is read and an
 * image saying none is where it stands at rest.
 */
const named = ({ name, share, text, unit = '' }: Gauge): Record<string, number | string> =>
  share === undefined
    ? { 'aria-label': `${name}: no reading`, role: 'img' }
    : {
        'aria-label': name,
        'aria-valuemax': 100,
        'aria-valuemin': 0,
        'aria-valuenow': Math.round(share * 100),
        'aria-valuetext': `${text} ${unit}`.trim(),
        role: 'meter'
      }

/**
 * Draws one stroke of a gauge along the path `d` in `stroke`, at `opacity` of
 * full.
 */
const stroked = (d: string, stroke: string, width: number, opacity = 1): VNode =>
  h('path', { d, fill: 'none', opacity, stroke, 'stroke-linecap': 'round', 'stroke-width': width })

/**
 * Draws the ticks around a dial's face, each fifth one longer and heavier,
 * those from the share `redline` on in the red zone's color and those up to
 * the share `filled` in `accent`.
 */
const ticked = (accent: string, filled: number, redline: number): VNode[] =>
  Array.from({ length: FACE.ticks + 1 }, (_, tick) => {
    const share = tick / FACE.ticks
    const at = FACE.from + share * FACE.span
    const major = tick % 5 === 0
    const [x1, y1] = point(FACE.cx, FACE.cy, FACE.r - (major ? 9 : 6), at)
    const [x2, y2] = point(FACE.cx, FACE.cy, FACE.r - 1.5, at)
    const stroke =
      share >= redline
        ? 'var(--lookout-redline)'
        : share <= filled + 0.005
          ? accent
          : major
            ? 'var(--vp-c-text-2)'
            : 'var(--lookout-tick)'
    return h('line', { stroke, 'stroke-width': major ? 1.8 : 1.1, x1, x2, y1, y2 })
  })

/**
 * Draws a short arc filled to the share read, from zero to `top`, under its
 * name and its reading, its bead at the end of the fill and at zero where no
 * value is read.
 */
export const bowed = (gauge: Gauge, top: string): VNode => {
  const { accent, name, share, text } = gauge
  const { cx, cy, from, r, span } = BOW
  const filled = clamp(share ?? 0)
  const to = from + filled * span
  const [x, y] = point(cx, cy, r, to)
  return h('div', { class: 'lookout-bow', ...named(gauge) }, [
    h('span', { class: 'lookout-pair' }, [
      h('span', { class: 'lookout-label' }, name),
      h('span', { class: 'lookout-value' }, text)
    ]),
    h('svg', { 'aria-hidden': 'true', viewBox: '0 0 152 42' }, [
      stroked(arc(cx, cy, r, from, from + span), 'var(--lookout-rim)', 3.5),
      filled > 0.01 ? stroked(arc(cx, cy, r, from, to), accent, 3.5) : null,
      h('text', { x: 38, y: 40 }, '0'),
      h('text', { x: 114, y: 40 }, top),
      h('circle', { cx: x, cy: y, fill: 'var(--vp-c-bg)', r: 2.4, stroke: accent, 'stroke-width': 1.4 })
    ])
  ])
}

/**
 * Draws a dial of 240 degrees over the line `under` it: its red zone, its
 * ticks and its sweep filled to the share read, and its needle standing there,
 * at zero where no value is read. The needle turns by a style, so a new
 * reading moves it there over a moment.
 */
export const dial = (gauge: Gauge, under: string): VNode => {
  const { accent, name, redline = Infinity, share, text, unit } = gauge
  const { cx, cy, from, r, span } = FACE
  const filled = clamp(share ?? 0)
  return h('div', { class: 'lookout-dial', ...named(gauge) }, [
    h('span', { class: 'lookout-label' }, name),
    h('svg', { 'aria-hidden': 'true', viewBox: '0 0 116 126' }, [
      h('circle', { class: 'lookout-dial-face', cx, cy, r: 56 }),
      stroked(arc(cx, cy, r, from, from + span), 'var(--lookout-rim)', 5),
      redline < 1
        ? stroked(arc(cx, cy, r, from + redline * span, from + span), 'var(--lookout-redline)', 5, 0.45)
        : null,
      filled > 0.01 ? stroked(arc(cx, cy, r, from, from + filled * span), accent, 5) : null,
      ...ticked(accent, filled, redline),
      h(
        'g',
        {
          class: 'lookout-needle',
          style: {
            transform: `rotate(${(from + 90 + filled * span).toFixed(1)}deg)`,
            transformOrigin: `${cx}px ${cy}px`
          }
        },
        [h('polygon', { fill: accent, points: `${cx - 2.1},${cy + 2.5} ${cx},${cy - r + 9} ${cx + 2.1},${cy + 2.5}` })]
      ),
      h('circle', { cx, cy, fill: 'var(--vp-c-bg)', r: 3.4, stroke: accent, 'stroke-width': 1.5 }),
      h('text', { class: 'lookout-dial-value', x: cx, y: 94 }, text),
      h('text', { x: cx, y: 109 }, unit)
    ]),
    h('span', { class: 'lookout-label' }, under)
  ])
}
