import { Radios, Slider, Toggle } from '@thermur/kit'
import { type VNode, h } from 'vue'

import { type Column, type Plume, leaned, shaped } from '../lib/lookout/crest.ts'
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
 * One slider shaping the plume: its name, the hundredths it runs between and
 * steps by, the hundredths it stands at for a plume, the plume it sets at a
 * number of them, and the measure of the standing plume it reads beside its
 * name.
 */
interface Shaper {
  at: (plume: Plume) => number
  max: number
  measure: 'breadth_m' | 'height_m' | 'lean_deg'
  min: number
  name: string
  set: (plume: Plume, at: number) => Plume
  step: number
}

/**
 * The sliders shaping the plume: its height as the share of the sky its
 * diamond stands up, its breadth against what the diamond's place gives it,
 * and its lean as the share of the sky's width the diamond stands across.
 */
const SHAPERS: readonly Shaper[] = [
  {
    at: ({ down }) => (1 - down) * 100,
    max: 92,
    measure: 'height_m',
    min: 12,
    name: 'Plume height',
    set: (plume, at) => ({ ...plume, down: 1 - at / 100 }),
    step: 1
  },
  {
    at: ({ breadth }) => breadth * 100,
    max: 175,
    measure: 'breadth_m',
    min: 55,
    name: 'Plume breadth',
    set: (plume, at) => ({ ...plume, breadth: at / 100 }),
    step: 5
  },
  {
    at: ({ across }) => across * 100,
    max: 90,
    measure: 'lean_deg',
    min: 10,
    name: 'Lateral lean',
    set: (plume, at) => ({ ...plume, across: at / 100 }),
    step: 1
  }
]

/**
 * Draws the box a key's flood spreads in.
 */
const flood = (): VNode => h('span', { 'aria-hidden': 'true', class: 'lookout-flood' })

/**
 * Draws the bench's name, the plume's size, and the capsule that sets the
 * fire, its bead on the side the fire stands at.
 */
const head = (deck: Deck): VNode => {
  const { breadth_m = '–', height_m = '–' } = deck.standing ?? {}
  const lit = deck.fire.value
  return h('div', { class: 'lookout-pair' }, [
    h('span', [
      h('span', { class: 'lookout-label' }, 'Plume bench'),
      h('span', { class: 'lookout-shape' }, lit ? `H ${height_m} m · W ${breadth_m} m` : 'Clear air')
    ]),
    h(
      Toggle,
      {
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
 * Draws one key of the bench, off and inert where it holds nothing to act on,
 * its reason in its title.
 */
const key = ({ flip, kind = 'switch', lines = false, name, on, reason }: BenchKey): VNode =>
  h(
    'button',
    {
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
      key({ flip: () => deck.waft(!deck.drafts.value), name: 'Updrafts', on: deck.drafts.value }),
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
 * Draws the three dials and the flock's response, its order and its time read
 * from the flight playing, and each gauge the fire's heat or a twin flight
 * would move standing at rest.
 */
const readings = (deck: Deck): VNode[] => {
  const reading = deck.reading.value
  const order = reading?.polarization
  return [
    h('div', { class: 'lookout-dials' }, [
      dial({ ...unread('Heat', 'MW'), redline: 0.75 }, '0–1.8k MW'),
      dial({ ...unread('Peak ΔT', 'Kelvin'), accent: 'var(--lookout-hot)', redline: 0.65 }, '0–45 K'),
      dial(
        {
          accent: 'var(--th-lead)',
          name: 'Order',
          text: order === undefined ? '–' : order.toFixed(2),
          unit: deck.lit.value ? 'Fire' : 'Clear',
          ...(order !== undefined && { share: order })
        },
        'Twin off'
      )
    ]),
    h('div', { class: 'lookout-response' }, [
      h('span', { class: 'lookout-pair' }, [
        h('span', { class: 'lookout-label' }, 'Flock response'),
        h('span', { class: 'lookout-value' }, `Time ${reading?.seconds.toFixed(1) ?? '–'} s`)
      ]),
      h('div', { class: 'lookout-bows' }, [
        bowed({ ...unread('Heated'), accent: 'var(--lookout-hot)' }, '100%'),
        bowed({ ...unread('Apart'), accent: 'var(--th-series-2)', text: 'Twin off' }, '60 m')
      ])
    ])
  ]
}

/**
 * Draws one slider shaping the plume under its name and what it reads of the
 * standing plume, a plume not yet set reading no height and no breadth.
 */
const shaper = (deck: Deck, { at, max, measure, min, name, set, step }: Shaper): VNode => {
  const view = deck.reading.value?.view
  const degrees = measure === 'lean_deg'
  const read = (standing: Column | undefined): number | string => standing?.[measure] ?? '–'
  const value = read(deck.standing)
  const text = degrees ? (typeof value === 'number' ? leaned(value) : value) : `${deck.fire.value ? value : 0} m`
  return h('div', { class: 'lookout-shaper' }, [
    h('span', { 'aria-hidden': 'true', class: 'lookout-pair' }, [
      h('span', { class: 'lookout-label' }, name),
      h('span', { class: 'lookout-value' }, text)
    ]),
    h(Slider, {
      label: name,
      max,
      min,
      spoken: (to: number) =>
        `${read(view && shaped(set(deck.plume.value, to), view))} ${degrees ? 'degrees' : 'meters'}` +
        (deck.fire.value ? '' : ', no fire set'),
      step,
      value: Math.round(at(deck.plume.value)),
      onChange: (to: number) => deck.shape(set(deck.plume.value, to))
    })
  ])
}

/**
 * Builds the gauge of a reading the page holds no value for, which stands at
 * rest.
 */
const unread = (name: string, unit?: string): Gauge => ({
  accent: 'var(--th-lead)',
  name,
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
    h(
      'div',
      { class: 'lookout-shapers' },
      SHAPERS.map(shape => shaper(deck, shape))
    ),
    ...readings(deck),
    h('hr', { class: 'lookout-rule' }),
    ...keys(deck)
  ])
