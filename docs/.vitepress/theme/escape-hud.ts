import { type VNode, h } from 'vue'

import type { WaveFrame } from '../lib/escape/data.ts'
import { HEAT_K, type LayerFocus } from '../lib/escape/drawing.ts'
import { DRONE_COUNT } from '../lib/escape/sweep.ts'
import { archIcon, birdIcon } from './escape-marks.ts'

/**
 * Props for rendering the top-right `KEY` hover-legend popover.
 */
export interface KeyPopoverProps {
  focusLayer: LayerFocus
  frame: WaveFrame
  keyOpen: boolean
  onFocus: (layer: LayerFocus) => void
  onHover: (open: boolean) => void
  onPin: () => void
  onToggle: (layer: LayerFocus) => void
}

/**
 * One legend row of the popover, naming a layer beside its mark and reading.
 */
interface KeyRow {
  icon: VNode
  layer: LayerFocus
  name: string
  value: string
}

/**
 * Renders the `KEY` button, its marks beside the label.
 */
function keyButton(keyOpen: boolean, onPin: () => void): VNode {
  return h(
    'button',
    {
      'aria-controls': 'escape-key-popover',
      'aria-expanded': String(keyOpen),
      class: 'escape-key-btn',
      onClick: onPin,
      type: 'button'
    },
    [
      h('span', { class: 'escape-key-glyphs' }, [
        birdIcon('var(--escape-vir-mark)', false, 12),
        birdIcon('var(--escape-ctrl-mark)', true, 12),
        archIcon('var(--escape-warm-mark)')
      ]),
      'KEY'
    ]
  )
}

/**
 * Renders the open popover, one button per legend row.
 */
function keyPopover(props: KeyPopoverProps): VNode {
  const { focusLayer, frame, onFocus, onToggle } = props
  return h(
    'div',
    { 'aria-label': 'Flight key', class: 'escape-key-pop', id: 'escape-key-popover', role: 'region' },
    keyRows(frame).map(row =>
      h(
        'button',
        {
          class: 'escape-key-row',
          'data-active': String(focusLayer === row.layer),
          key: row.name,
          onClick: () => onToggle(row.layer),
          onFocus: () => onFocus(row.layer),
          onMouseenter: () => onFocus(row.layer),
          onMouseleave: () => onFocus('all'),
          type: 'button'
        },
        [row.icon, h('span', { class: 'escape-key-name' }, row.name), h('span', { class: 'escape-key-val' }, row.value)]
      )
    )
  )
}

/**
 * Lists the legend rows with their readings at `frame`.
 */
function keyRows(frame: WaveFrame): readonly KeyRow[] {
  return [
    {
      icon: birdIcon('var(--escape-vir-ink)', false, 15),
      layer: 'fire',
      name: 'FIRING',
      value: `${frame.firing}/${DRONE_COUNT}`
    },
    {
      icon: birdIcon('var(--escape-vir-mark)', false, 15),
      layer: 'fire',
      name: 'ALARMED',
      value: `${frame.alarmed}/${DRONE_COUNT}`
    },
    {
      icon: birdIcon('var(--escape-ctrl-mark)', true, 15),
      layer: 'ctrl',
      name: 'THERMAL CTRL',
      value: `${frame.ctrlRadiusM}M`
    },
    { icon: archIcon('var(--escape-warm-mark)'), layer: 'heat', name: 'HEAT', value: `+${HEAT_K.join('/')}K` }
  ]
}

/**
 * Renders the top-right badge, placing the flock's center against the front,
 * beside the `KEY` hover-legend popover.
 */
export function renderKeyHud(props: KeyPopoverProps): VNode {
  const { frame, keyOpen, onHover, onPin } = props
  return h('div', { class: 'escape-hud' }, [
    h(
      'span',
      { class: 'escape-clear-tag' },
      `CENTER ${Math.abs(frame.aheadM)}M ${frame.aheadM < 0 ? 'BEHIND' : 'AHEAD'}`
    ),
    h(
      'div',
      {
        class: 'escape-key-wrap',
        onFocusin: () => onHover(true),
        onFocusout: (event: FocusEvent) => {
          if (!(event.currentTarget as HTMLElement).contains(event.relatedTarget as Node | null)) onHover(false)
        },
        onMouseenter: () => onHover(true),
        onMouseleave: () => onHover(false)
      },
      [keyButton(keyOpen, onPin), keyOpen && keyPopover(props)]
    )
  ])
}
