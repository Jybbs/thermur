import { type VNode, h } from 'vue'

/**
 * Curved M-wing starling silhouette used for the title badge and legend marks.
 */
const BIRD_M_FILL =
  'M1.0 9.4 C3.4 3.4 6.6 3.0 8.8 7.6 C10.4 3.4 13.6 2.8 16.4 6.2 C14.0 5.4 11.4 6.6 9.6 10.6 C7.6 7.0 4.6 6.4 1.0 9.4 Z'

/**
 * Curved M-wing soaring outline used for the thermal-only control mark.
 */
const BIRD_M_STROKE = 'M1.4 9.6 C3.8 3.6 6.8 3.4 8.8 7.8 C10.6 3.4 13.6 3.0 16.0 6.4'

/**
 * Renders the concentric dashed updraft contour mark in `color`.
 */
export function archIcon(color: string): VNode {
  return h('svg', { 'aria-hidden': 'true', height: 14, viewBox: '0 0 16 16', width: 14 }, [
    h('path', {
      d: 'M2 13 A11 11 0 0 1 13 2',
      fill: 'none',
      stroke: color,
      'stroke-dasharray': '2.5 2',
      'stroke-width': 1.4
    }),
    h('path', { d: 'M2 13 A6.5 6.5 0 0 1 8.5 6.5', fill: 'none', opacity: 0.7, stroke: color, 'stroke-width': 1.2 })
  ])
}

/**
 * Renders a filled or outlined M-wing bird badge in `color`.
 */
export function birdIcon(color: string, outline = false, size = 15): VNode {
  const path = outline
    ? h('path', {
        d: BIRD_M_STROKE,
        fill: 'none',
        stroke: color,
        'stroke-linecap': 'round',
        'stroke-linejoin': 'round',
        'stroke-width': 1.7
      })
    : h('path', { d: BIRD_M_FILL, fill: color })
  return h('svg', { 'aria-hidden': 'true', height: Math.round(size * 0.82), viewBox: '0 0 18 14', width: size }, [path])
}
