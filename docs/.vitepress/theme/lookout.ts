import { Slider, onMotion } from '@thermur/kit'
import { type VNode, defineComponent, h } from 'vue'

import { useStage } from '../lib/canvas/mount.ts'
import { SHAPE, UPRIGHT, dragged, held, leaned, shaped } from '../lib/lookout/crest.ts'
import { Deck } from '../lib/lookout/deck.ts'
import * as flocks from '../lib/lookout/flocks.ts'
import { Presses } from '../lib/lookout/press.ts'
import { bench } from './lookout-bench.ts'

/**
 * The line under the flight: what the diamond does, and what the Neighbors key
 * does while its lines are hidden and while they are shown.
 */
const CAPTION = {
  hidden:
    'Neighbors draws blue lines from one marked drone to the flockmates it steers by. It only shows them; the ' +
    'flight stays the same.',
  shape: 'Drag the diamond or use the Plume Bench to shape the fire above the fixed hearth.',
  shown: 'Blue lines join the marked drone to the flockmates it steers by.'
} as const
/**
 * The corners of the diamond's rim and of the core inside it, in a box 44 by
 * 44.
 */
const DIAMOND = { core: '22,13 31,22 22,31 13,22', rim: '22,7 37,22 22,37 7,22' } as const
/**
 * The share of the sky one press of an arrow key moves the diamond, and the
 * share it moves with Shift held.
 */
const NUDGE = { fine: 0.03, shifted: 0.08 } as const
/**
 * The measure of the plume each arrow key moves the diamond along and the way
 * it moves it.
 */
const NUDGES = {
  ArrowDown: ['down', 1],
  ArrowLeft: ['across', -1],
  ArrowRight: ['across', 1],
  ArrowUp: ['down', -1]
} as const
/**
 * The flock sizes the rail names beneath its track.
 */
const SIZE_MARKS = [flocks.DRONES.min, 100, flocks.DRONES.value, flocks.DRONES.max]
/**
 * The pixels the diamond's tag needs beside it, short of which it stands on
 * the diamond's other side: from the plane's east edge, and from its west
 * edge for a diamond west of the hearth.
 */
const TAG = { east: 120, west: 125 } as const

/**
 * Draws the diamond over a set fire's plume, dragged or moved by the arrow
 * keys to set the plume's height, its lean, and with them its breadth, Home
 * standing the plume upright over the hearth.
 */
const pin = (deck: Deck): VNode | null => {
  const view = deck.reading.value?.view
  const standing = deck.standing
  if (!deck.fire.value || !view || !standing) return null
  const plume = deck.plume.value
  const { height_m, lean_deg, x, y } = standing
  return h(
    'div',
    {
      'aria-label': 'Plume crest',
      'aria-orientation': 'vertical',
      'aria-valuemax': shaped({ ...plume, down: SHAPE.down.min }, view).height_m,
      'aria-valuemin': shaped({ ...plume, down: SHAPE.down.max }, view).height_m,
      'aria-valuenow': height_m,
      'aria-valuetext': `${height_m} meters high, leaning ${lean_deg} degrees`,
      class: ['lookout-pin', { 'lookout-pin-left': x > view.ox * 2 - TAG.east || (x < view.ox && x > TAG.west) }],
      role: 'slider',
      style: { left: `${x}px`, top: `${y}px` },
      tabindex: 0,
      onKeydown: (event: KeyboardEvent) => {
        const nudge = NUDGES[event.key as keyof typeof NUDGES]
        if (!nudge && event.key !== 'Home') return
        event.preventDefault()
        if (!nudge) return deck.shape(UPRIGHT)
        const [measure, way] = nudge
        const by = way * (event.shiftKey ? NUDGE.shifted : NUDGE.fine)
        deck.shape({ ...plume, [measure]: held(measure, plume[measure] + by) })
      },
      onPointerdown: (event: PointerEvent) => (event.currentTarget as Element).setPointerCapture(event.pointerId),
      onPointermove: (event: PointerEvent) => {
        const target = event.currentTarget as HTMLElement
        if (!target.hasPointerCapture(event.pointerId)) return
        deck.shape(dragged(plume, view, ...pointed(event, target.parentElement!)))
      }
    },
    [
      h('svg', { 'aria-hidden': 'true', viewBox: '0 0 44 44' }, [
        h('polygon', { points: DIAMOND.rim }),
        h('polygon', { points: DIAMOND.core }),
        h('circle', { cx: 22, cy: 22, r: 2.6 })
      ]),
      h('span', { 'aria-hidden': 'true' }, `${height_m} m · ${leaned(lean_deg, '+')}`)
    ]
  )
}

/**
 * Finds where the pointer of `event` stands on the plane inside `field`, in
 * the pixels the flight is drawn in.
 */
const pointed = (event: MouseEvent, field: HTMLElement): [number, number] => {
  const box = field.getBoundingClientRect()
  return [event.clientX - box.left - field.clientLeft, event.clientY - box.top - field.clientTop]
}

/**
 * Draws the rail setting the flock's size on a log scale, the sizes it names
 * hung beneath it and the plan's default marked among them, the size let go
 * flown.
 */
const rail = (deck: Deck): VNode => {
  const { DRONES, railed, sized } = flocks
  const size = deck.size.value
  const low = railed(DRONES.min)
  const span = railed(DRONES.max) - low
  return h('div', { class: 'lookout-rail' }, [
    h('span', { 'aria-hidden': 'true' }, [
      h('span', { class: 'lookout-label' }, 'Flock size'),
      h('span', { class: 'lookout-count' }, size.toLocaleString('en-US'))
    ]),
    h('div', [
      h(Slider, {
        label: 'Drones in the flock',
        max: railed(DRONES.max),
        min: low,
        spoken: (at: number) => flocks.spoken(sized(at)),
        step: 0.0001,
        stops: DRONES.stops.map(railed),
        value: railed(size),
        onChange: (at: number) => {
          deck.size.value = sized(at)
        },
        onCommit: (at: number) => deck.fly(sized(at))
      }),
      h(
        'div',
        { 'aria-hidden': 'true', class: 'lookout-scale' },
        SIZE_MARKS.map(mark =>
          h(
            'span',
            {
              class: { 'lookout-default': mark === DRONES.value },
              style: { left: `${(100 * (railed(mark) - low)) / span}%` }
            },
            [mark.toLocaleString('en-US'), mark === DRONES.value ? h('span', 'Default') : null]
          )
        )
      )
    ])
  ])
}

/**
 * Builds the listeners at which `deck` forgets a refused shape: a pointer
 * pressed and a key newly pressed, a held key's repeats left out. Each
 * captures, so it runs ahead of the control the press lands on.
 */
const renewing = (deck: Deck): Record<string, (event: KeyboardEvent) => void> => ({
  onKeydownCapture: event => {
    if (!event.repeat) deck.forget()
  },
  onPointerdownCapture: () => deck.forget()
})

/**
 * The Lookout: a flight of the composite seen from the side on a plane fixed
 * on the hearth, the diamond at the crest of a set fire's plume over it, the
 * Plume Bench beside it, and the rail setting the flock's size beneath. A press on the plane stands the crest
 * there, setting the fire where none is. The flight flies in the page, or
 * through the package's graph where `thermur watch` opened the page. A shape
 * refused is asked for again at the next drag or key press on it. Each key
 * of the bench answers its press with a squash and a spring back, and the
 * speeds pour their thumb from one to the next, all of which stand still for a
 * reader who prefers reduced motion and while the page's pause is on.
 */
export default defineComponent({
  name: 'LookoutFlight',
  setup() {
    const deck = new Deck()
    const presses = new Presses()
    const host = useStage(box => {
      const release = onMotion(() => presses.clear())
      deck.mount(box)
      return {
        destroy: () => {
          release()
          presses.clear()
          deck.destroy()
        }
      }
    })
    const placed = (event: MouseEvent): void => {
      const view = deck.reading.value?.view
      if (!view || view.scale <= 0) return
      deck.shape(dragged(deck.plume.value, view, ...pointed(event, event.currentTarget as HTMLElement)))
    }
    const renewed = renewing(deck)
    return () => {
      const lit = deck.fire.value
      return h('figure', { class: 'lookout', onClick: (event: MouseEvent) => presses.answer(event), ...renewed }, [
        h('div', { class: 'lookout-grid' }, [
          h('div', { class: 'lookout-plane' }, [
            h('div', { class: 'lookout-field' }, [
              h('div', {
                'aria-label': `The flock seen from the side, ${lit ? 'over a fire set at the hearth' : 'in clear air'}`,
                class: 'lookout-stage',
                ref: host,
                role: 'img',
                onClick: placed
              }),
              h('span', { class: 'lookout-hearth' }, `Hearth (0, 0) · ${lit ? 'Anchored' : 'Clear air'}`),
              pin(deck)
            ]),
            h('p', { class: 'lookout-caption' }, [
              `${CAPTION.shape} `,
              h('span', { 'aria-live': 'polite' }, deck.marked.value ? CAPTION.shown : CAPTION.hidden)
            ])
          ]),
          bench(deck)
        ]),
        rail(deck)
      ])
    }
  }
})
