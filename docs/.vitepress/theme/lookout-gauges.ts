import { type VNode, h } from 'vue'

import { clamp } from '../lib/common.ts'
import { arc, point } from '../lib/lookout/dials.ts'

/**
 * One gauge of the bench: its accent, its name, the line under it, the reading
 * it shows, the share of its scale the reading fills, left out where no value
 * is read, and the unit set beneath the reading.
 */
export interface Gauge {
  accent: string
  name: string
  note: string
  text: string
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
 * image saying why where none is.
 */
const named = ({ name, note, share, text, unit = '' }: Gauge): Record<string, number | string> =>
  share === undefined
    ? { 'aria-label': `${name}: ${note}`, role: 'img' }
    : {
        'aria-label': name,
        'aria-valuemax': 100,
        'aria-valuemin': 0,
        'aria-valuenow': Math.round(share * 100),
        'aria-valuetext': `${text} ${unit}`.trim(),
        role: 'meter'
      }

/**
 * Draws one stroke of a gauge along the path `d` in `stroke`.
 */
const stroked = (d: string, stroke: string, width: number): VNode =>
  h('path', { d, fill: 'none', stroke, 'stroke-linecap': 'round', 'stroke-width': width })

/**
 * Draws the ticks around a dial's face, those up to the share `filled` in
 * `accent` where a value is read.
 */
const ticked = (accent: string, filled: number, read: boolean): VNode[] =>
  Array.from({ length: FACE.ticks + 1 }, (_, tick) => {
    const at = FACE.from + (tick / FACE.ticks) * FACE.span
    const [x1, y1] = point(FACE.cx, FACE.cy, tick % 5 === 0 ? FACE.r - 9 : FACE.r - 6, at)
    const [x2, y2] = point(FACE.cx, FACE.cy, FACE.r - 1.5, at)
    const stroke = read && tick / FACE.ticks <= filled ? accent : 'var(--lookout-tick)'
    return h('line', { stroke, 'stroke-width': 1.2, x1, x2, y1, y2 })
  })

/**
 * Draws a short arc filled to the share read, from zero to `top`, under its
 * name and its reading, or bare over the line saying why where no value is
 * read.
 */
export const bowed = (gauge: Gauge, top: string): VNode => {
  const { accent, name, note, share, text } = gauge
  const { cx, cy, from, r, span } = BOW
  const to = from + clamp(share ?? 0) * span
  const [x, y] = point(cx, cy, r, to)
  return h('div', { class: 'lookout-bow', ...named(gauge) }, [
    h('span', { class: 'lookout-pair' }, [
      h('span', { class: 'lookout-label' }, name),
      h('span', { class: 'lookout-value' }, text)
    ]),
    h('svg', { 'aria-hidden': 'true', viewBox: '0 0 152 42' }, [
      stroked(arc(cx, cy, r, from, from + span), 'var(--lookout-rim)', 3.5),
      share === undefined ? null : stroked(arc(cx, cy, r, from, to), accent, 3.5),
      share === undefined
        ? null
        : h('circle', { cx: x, cy: y, fill: 'var(--vp-c-bg)', r: 2.4, stroke: accent, 'stroke-width': 1.4 }),
      h('text', { x: 38, y: 40 }, '0'),
      h('text', { x: 114, y: 40 }, top)
    ]),
    h('span', { class: 'lookout-label' }, note)
  ])
}

/**
 * Draws a dial of 240 degrees, its ticks and its sweep filled to the share
 * read and its needle standing there, or bare where no value is read.
 */
export const dial = (gauge: Gauge): VNode => {
  const { accent, name, note, share, text, unit } = gauge
  const { cx, cy, from, r, span } = FACE
  const filled = clamp(share ?? 0)
  return h('div', { class: 'lookout-dial', ...named(gauge) }, [
    h('span', { class: 'lookout-label' }, name),
    h('svg', { 'aria-hidden': 'true', viewBox: '0 0 116 116' }, [
      h('circle', { class: 'lookout-dial-face', cx, cy, r: 56 }),
      stroked(arc(cx, cy, r, from, from + span), 'var(--lookout-rim)', 5),
      filled > 0.01 ? stroked(arc(cx, cy, r, from, from + filled * span), accent, 5) : null,
      ...ticked(accent, filled, share !== undefined),
      share === undefined
        ? null
        : h('polygon', {
            fill: accent,
            points: `${cx - 2.1},${cy + 2.5} ${cx},${cy - r + 9} ${cx + 2.1},${cy + 2.5}`,
            transform: `rotate(${from + 90 + filled * span} ${cx} ${cy})`
          }),
      h('circle', { cx, cy, fill: 'var(--vp-c-bg)', r: 3.4, stroke: accent, 'stroke-width': 1.5 }),
      h('text', { class: 'lookout-dial-value', x: cx, y: 91 }, text),
      h('text', { x: cx, y: 105 }, unit)
    ]),
    h('span', { class: 'lookout-label' }, note)
  ])
}
