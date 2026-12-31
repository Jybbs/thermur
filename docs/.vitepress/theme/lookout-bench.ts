import { Radios, Slider, Toggle } from '@thermur/kit'
import { type VNode, h } from 'vue'

import type { Plume } from '../lib/lookout/blaze.ts'
import { SHAPE, held, leaned } from '../lib/lookout/crest.ts'
import type { Deck } from '../lib/lookout/deck.ts'
import type { KeyKind } from '../lib/lookout/press.ts'
import { type Gauge, bowed, dial } from './lookout-gauges.ts'

/**
 * One key of the bench: its name, what a press does, the kind its press is
 * answered as, whether it shows the neighbor lines, whether it is on, and why
 * it holds nothing to act on, left out where it acts.
 */
interface BenchKey {
  name: string
  flip?: () => void
  kind?: KeyKind
  lines?: boolean
  on?: boolean
  reason?: string | undefined
}

/**
 * The flame the fire's bead carries, in a box 16 by 16.
 */
const FLAME =
  'M8 1.5c.6 2.2 3.6 3.7 3.6 7.1a3.6 3.6 0 0 1-7.2 0c0-1.7.8-2.7 1.7-3.5.2 1 .8 1.8 1.5 2C7.2 5.3 7.4 3.3 8 1.5z'
/**
 * The loop the replay key carries, in a box 16 by 16.
 */
const LOOP = 'M3.2 5.2A5.6 5.6 0 1 1 2.6 9.4M2.6 2.4v3.4H6'
/**
 * The id of the line saying why the fire leaves the flight as it was.
 */
const NOTE = 'lookout-fire-note'
/**
 * The speeds the flight plays at, each a multiple of its own.
 */
const PACES = [
  { value: '1', words: '1×' },
  { value: '2', words: '2×' },
  { value: '4', words: '4×' }
] as const
/**
 * Why a key holds nothing to act on: the flock reads no heat for it to show,
 * or the flight playing holds no senders to join.
 */
const REASONS = {
  heat: 'Waits on the heat the flock does not read yet',
  ranks: 'Shown on a flight flown in the page'
} as const
/**
 * The sliders shaping the plume, each a measure of it under its name.
 */
const SHAPERS = [
  { measure: 'height_m', name: 'Plume height' },
  { measure: 'breadth_m', name: 'Plume breadth' },
  { measure: 'lean_deg', name: 'Lateral lean' }
] as const
/**
 * The line the Lookout carries beside the bench, naming why a press of the
 * fire leaves the flight as it was and what the empty gauges and the dashed
 * keys wait on.
 */
const UNFELT =
  'The flame is only a picture. The flock reads no heat yet, so it flies the same with the fire set or not. ' +
  'Heat, Peak ΔT, Heated, Apart, Updrafts, and Twin wait on that heat, and Neighbors shows on a flight flown in ' +
  'the page.'

/**
 * Draws the box a key's flood spreads in.
 */
const flood = (): VNode => h('span', { 'aria-hidden': 'true', class: 'lookout-flood' })

/**
 * Draws the bench's name, the plume's size, and the capsule that sets the
 * fire, its bead on the side the fire stands at.
 */
const head = (deck: Deck): VNode => {
  const { breadth_m, height_m } = deck.plume.value
  const lit = deck.fire.value
  return h('div', { class: 'lookout-pair' }, [
    h('span', [
      h('span', { class: 'lookout-label' }, 'Plume bench'),
      h('span', { class: 'lookout-shape' }, lit ? `H ${height_m} m · W ${breadth_m} m` : 'Clear air')
    ]),
    h(
      Toggle,
      {
        'aria-describedby': NOTE,
        class: 'lookout-fire',
        'data-press': 'fire',
        label: 'Fire beneath the flock',
        // A second press can arrive before the button reflects the first.
        onChange: () => deck.fly(deck.size.value, !deck.fire.value),
        pressed: lit
      },
      {
        default: () => [
          flood(),
          h('span', { 'aria-hidden': 'true' }, lit ? 'Fire on' : 'Fire off'),
          h('svg', { 'aria-hidden': 'true', class: 'lookout-mark', viewBox: '0 0 16 16' }, [h('path', { d: FLAME })])
        ]
      }
    )
  ])
}

/**
 * Draws one key of the bench, dashed and inert where it holds nothing to act
 * on, its reason in its title and in the line beside the bench.
 */
const key = ({ flip, kind = 'switch', lines = false, name, on, reason }: BenchKey): VNode =>
  h(
    'button',
    {
      'aria-describedby': reason === undefined ? undefined : NOTE,
      'aria-disabled': reason === undefined ? undefined : 'true',
      'aria-pressed': kind === 'switch' ? (on ?? false) : undefined,
      class: ['lookout-key', { 'lookout-key-lines': lines }],
      'data-press': reason === undefined ? kind : undefined,
      onClick: reason === undefined ? flip : undefined,
      title: reason,
      type: 'button'
    },
    [
      flood(),
      h('span', name),
      kind === 'switch'
        ? h('span', { 'aria-hidden': 'true', class: 'lookout-key-track' }, [h('i', { class: 'lookout-mark' })])
        : h('svg', { 'aria-hidden': 'true', class: 'lookout-mark', viewBox: '0 0 16 16' }, [h('path', { d: LOOP })])
    ]
  )

/**
 * Draws the playback speeds and the bench's keys.
 */
const keys = (deck: Deck): VNode[] => {
  const marked = deck.marked.value
  return [
    h(Radios, {
      class: 'lookout-pace',
      'data-press': 'pace',
      label: 'Playback speed',
      options: PACES,
      value: String(deck.pace.value),
      onChange: (pace: string) => deck.quicken(Number(pace))
    }),
    h('div', { class: 'lookout-keys' }, [
      key({ name: 'Updrafts', reason: REASONS.heat }),
      key({
        flip: () => deck.trace(!marked),
        lines: true,
        name: 'Neighbors',
        on: marked,
        reason: deck.ranked.value ? undefined : REASONS.ranks
      }),
      key({ name: 'Twin', reason: REASONS.heat }),
      key({ flip: () => void deck.fly(deck.size.value), kind: 'replay', name: 'Replay' })
    ])
  ]
}

/**
 * Draws the three dials and the flock's response, its order, its groups, and
 * its time read from the flight playing, the order under the air that flight
 * was flown in, and every reading the fire would give left empty.
 */
const readings = (deck: Deck): VNode[] => {
  const reading = deck.reading.value
  const order = reading?.polarization
  return [
    h('div', { class: 'lookout-dials' }, [
      dial(unread('Heat', 'MW')),
      dial(unread('Peak ΔT', 'Kelvin')),
      dial({
        accent: 'var(--th-lead)',
        name: 'Order',
        note: order === undefined ? 'No flight yet' : 'No twin flown',
        text: order === undefined ? '–' : order.toFixed(2),
        unit: deck.lit.value ? 'Fire' : 'Clear',
        ...(order !== undefined && { share: order })
      })
    ]),
    h('div', { class: 'lookout-response' }, [
      h('span', { class: 'lookout-pair' }, [
        h('span', { class: 'lookout-label' }, 'Flock response'),
        h('span', { class: 'lookout-value' }, [
          `Groups ${reading?.groups ?? '–'} · Time ${reading?.seconds.toFixed(1) ?? '–'} s`
        ])
      ]),
      h('div', { class: 'lookout-bows' }, [
        bowed(unread('Heated'), '100%'),
        bowed({ ...unread('Apart'), note: 'No twin flown' }, '60 m')
      ])
    ])
  ]
}

/**
 * Draws one slider of the plume's `measure` under its name and its value, a
 * plume not yet set standing at no height and no breadth.
 */
const shaper = (deck: Deck, measure: keyof Plume, name: string): VNode => {
  const value = deck.plume.value[measure]
  const degrees = measure === 'lean_deg'
  const text = degrees ? leaned(value) : `${deck.fire.value ? value : 0} m`
  return h('div', { class: 'lookout-shaper' }, [
    h('span', { 'aria-hidden': 'true', class: 'lookout-pair' }, [
      h('span', { class: 'lookout-label' }, name),
      h('span', { class: 'lookout-value' }, text)
    ]),
    h(Slider, {
      ...SHAPE[measure],
      label: name,
      spoken: (set: number) => `${set} ${degrees ? 'degrees' : 'meters'}${deck.fire.value ? '' : ', no fire set'}`,
      value,
      onChange: (set: number) => deck.shape({ ...deck.plume.value, [measure]: held(measure, set) })
    })
  ])
}

/**
 * Builds the gauge of a reading the fire would give, which holds no value
 * while the flock reads no heat.
 */
const unread = (name: string, unit?: string): Gauge => ({
  accent: 'var(--th-lead)',
  name,
  note: 'No fire data',
  text: '–',
  ...(unit !== undefined && { unit })
})

/**
 * Draws the Plume Bench: the fire, the plume's shape, the gauges, the playback
 * speeds, and the keys.
 */
export const bench = (deck: Deck): VNode =>
  h('aside', { 'aria-label': 'Plume bench', class: 'lookout-bench' }, [
    head(deck),
    h('hr', { class: 'lookout-rule' }),
    ...SHAPERS.map(({ measure, name }) => shaper(deck, measure, name)),
    ...readings(deck),
    h('hr', { class: 'lookout-rule' }),
    ...keys(deck)
  ])

/**
 * Draws the line saying why the fire leaves the flight as it was and what the
 * bench's empty gauges and dashed keys wait on, which the fire's capsule and
 * each dashed key name as their description.
 */
export const footnote = (): VNode => h('p', { class: 'lookout-note', id: NOTE }, UNFELT)
