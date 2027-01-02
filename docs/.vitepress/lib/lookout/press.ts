import { still } from '@thermur/kit'
import { nextTick } from 'vue'

import * as common from '../common.ts'

/**
 * A kind of key the bench carries: the capsule that sets the fire, a radio of
 * the playback speed, the key that flies the flight again, and a key that
 * switches a layer of the drawing on or off.
 */
export type KeyKind = (typeof KEY_KINDS)[number]

/**
 * What one kind of key plays on its mark at a press: the frames, turned by
 * whether the press left the key on, the milliseconds they take, and whether
 * a flood spreads from the mark, where the press left the key on or either
 * way.
 */
interface Reply {
  flood: 'always' | 'on'
  frames: (on: boolean) => Keyframe[]
  ms: number
}

/**
 * What finds the box a key's flood spreads in.
 */
const BED = '.lookout-flood'
/**
 * The curve a press plays its frames on where they name none.
 */
const EASE = 'cubic-bezier(0.24, 0, 0.22, 1)'
/**
 * The flood a press spreads from a key's mark: a disc 2.2 of the key's width
 * across, growing from nothing as it fades.
 */
const FLOOD = {
  frames: [
    { opacity: 1, scale: 0 },
    { offset: 0.55, opacity: 0.8 },
    { opacity: 0, scale: 1 }
  ],
  spread: 2.2,
  timing: { duration: 640, easing: 'cubic-bezier(0.2, 0.7, 0.2, 1)', fill: 'both' }
} as const
/**
 * Every kind of key the bench carries, by the name its press is answered
 * under.
 */
const KEY_KINDS = ['fire', 'pace', 'replay', 'switch'] as const
/**
 * What finds the mark a key carries: the bead, the loop, or the thumb under
 * the speeds.
 */
const MARKS = '.lookout-mark, .kit-radios-thumb'
/**
 * What matches a key a press left on.
 */
const ON = '[aria-pressed=true], [data-state=checked]'
/**
 * How the thumb under the speeds pours from one speed to the next: the
 * milliseconds and the curve it takes, the pixels it overshoots and falls back
 * by, and the frames the words of the speed it lands under darken on, light
 * again once the thumb is under them.
 */
const POUR = {
  back: 2,
  ink: {
    frames: [
      { color: 'var(--vp-c-text-1)' },
      { color: 'var(--vp-c-text-1)', offset: 0.34 },
      { color: 'var(--th-ground)', offset: 0.6 },
      { color: 'var(--th-ground)' }
    ],
    timing: { duration: 570, easing: 'linear' }
  },
  over: 5,
  timing: { duration: 560, easing: 'ease-in-out' }
} as const
/**
 * What each kind of key but a speed plays on its mark: the fire's bead turns
 * over as it crosses, the replay's loop winds once around, and a switch's bead
 * stretches and rounds again.
 */
const REPLIES = {
  fire: {
    flood: 'always',
    frames: on => [
      { rotate: on ? '-200deg' : '200deg', scale: '1 1' },
      { offset: 0.4, scale: '1.35 0.78' },
      { rotate: '0deg', scale: '1 1' }
    ],
    ms: 620
  },
  replay: {
    flood: 'always',
    frames: () => [
      { rotate: '0deg' },
      { offset: 0.6, rotate: '-360deg', scale: '1.3' },
      { rotate: '-360deg', scale: '1' }
    ],
    ms: 700
  },
  switch: {
    flood: 'on',
    frames: () => [
      { height: '10px', width: '10px' },
      { height: '7px', offset: 0.3, width: '19px' },
      { height: '12px', offset: 0.62, width: '8px' },
      { height: '10px', width: '10px' }
    ],
    ms: 520
  }
} satisfies Record<Exclude<KeyKind, 'pace'>, Reply>
/**
 * The squash a key springs back from once a press lets go, wide and flat
 * first and settling by smaller turns each way.
 */
const WOBBLE = {
  frames: [
    { scale: '1.08 0.82' },
    { offset: 0.3, scale: '0.93 1.14' },
    { offset: 0.52, scale: '1.05 0.94' },
    { offset: 0.74, scale: '0.98 1.03' },
    { scale: '1 1' }
  ],
  timing: { duration: 620, easing: 'ease-out' }
} as const

/**
 * The motion the bench's keys answer a press with, each key's animations kept
 * apart and the speeds counted as one key, so a second press of one key ends
 * its own and leaves the others running, and a press of one speed ends what
 * the speed before still plays. It plays nothing for a reader who prefers
 * reduced motion or while
 * the page's pause is on, and `clear` ends every animation in flight and takes
 * each flood it spread out of the page.
 */
export class Presses {
  readonly #running = new Map<Element, Set<Animation>>()

  /**
   * Spreads a flood across `key` from the middle of `from`, in the box of
   * `key` classed for it.
   */
  #flood(from: Element, key: HTMLElement): void {
    const bed = key.querySelector(BED)!
    const [inner, outer] = [from.getBoundingClientRect(), key.getBoundingClientRect()]
    const size = outer.width * FLOOD.spread
    const disc = document.createElement('i')
    disc.style.left = `${inner.left - outer.left + (inner.width - size) / 2}px`
    disc.style.top = `${inner.top - outer.top + (inner.height - size) / 2}px`
    disc.style.width = disc.style.height = `${size}px`
    bed.append(disc)
    this.#play(FLOOD.frames, key, disc, FLOOD.timing, true)
  }

  /**
   * Plays `frames` on `node` among the animations of `key`, taking the node
   * out of the page once they finish or are canceled where `spent` holds.
   */
  #play(
    frames: readonly Keyframe[],
    key: Element,
    node: Element,
    timing: KeyframeAnimationOptions,
    spent = false
  ): void {
    const effect = node.animate([...frames], { easing: EASE, ...timing })
    const group = common.cached(this.#running, key, () => new Set<Animation>())
    const ended = (): void => {
      group.delete(effect)
      if (spent) node.remove()
    }
    group.add(effect)
    void effect.finished.then(ended, ended)
  }

  /**
   * Pours `thumb` from the pixels `from` to under the speed `key`, among the
   * animations of the `speeds` it is one of: it stretches flat across the way
   * between them, gathers narrow and tall past the key, falls back wide, and
   * settles, the key's words darkening until it arrives. A press of the speed
   * it already stands under pours nothing.
   */
  #pour(speeds: Element, key: HTMLElement, thumb: Element, from: number): void {
    const [to, wide] = [key.offsetLeft, key.offsetWidth]
    const way = Math.sign(to - from)
    if (!way) return
    const reach = Math.min(from, to) + (way < 0 ? wide * 0.25 : 0)
    this.#play(
      [
        { left: `${from}px`, scale: '1 1', width: `${wide}px` },
        { left: `${reach}px`, offset: 0.36, scale: '1 0.66', width: `${Math.abs(to - from) + wide * 0.75}px` },
        { left: `${to + way * POUR.over}px`, offset: 0.66, scale: '1 1.14', width: `${wide - 9}px` },
        { left: `${to - way * POUR.back}px`, offset: 0.84, scale: '1 0.95', width: `${wide + 4}px` },
        { left: `${to}px`, scale: '1 1', width: `${wide}px` }
      ],
      speeds,
      thumb,
      POUR.timing
    )
    this.#play(POUR.ink.frames, speeds, key, POUR.ink.timing)
  }

  /**
   * Plays the squash on `key`, a key of `kind` the press left on or off, and
   * what its kind plays on its `mark`, a speed's thumb pouring from the pixels
   * `from`, ending what an earlier press of `pressed` still plays. A speed's
   * `pressed` is the group of speeds it is one of, and any other key's is the
   * key.
   */
  #reply(pressed: HTMLElement, key: HTMLElement, kind: KeyKind, mark: HTMLElement, on: boolean, from: number): void {
    this.#stop(pressed)
    if (still()) return
    this.#play(WOBBLE.frames, pressed, key, WOBBLE.timing)
    if (kind === 'pace') return this.#pour(pressed, key, mark, from)
    const { flood, frames, ms } = REPLIES[kind]
    this.#play(frames(on), pressed, mark, { duration: ms })
    if (flood === 'always' || on) this.#flood(mark, key)
  }

  /**
   * Ends every animation a press of `key` started.
   */
  #stop(key: Element): void {
    for (const effect of this.#running.get(key) ?? []) effect.cancel()
  }

  /**
   * Answers the click `event` where it pressed a key of the bench, once the
   * page shows what the press set. A key names its kind in `data-press`, and a
   * group of speeds names it for its radios, each answered at the click of its
   * input, which a press of its words and an arrow key both send. The thumb
   * under the speeds is measured at the click, while it still stands under the
   * speed before.
   */
  async answer(event: Event): Promise<void> {
    const target = event.target as Element
    const pressed = target.closest<HTMLElement>('[data-press]')
    const kind = KEY_KINDS.find(each => each === pressed?.dataset.press)
    if (!pressed || !kind) return
    const key = kind === 'pace' ? target.closest<HTMLElement>('input')?.closest('label') : pressed
    if (!key) return
    const mark = pressed.querySelector<HTMLElement>(MARKS)!
    const from = mark.offsetLeft
    await nextTick()
    this.#reply(pressed, key, kind, mark, key.matches(ON), from)
  }

  clear(): void {
    for (const key of this.#running.keys()) this.#stop(key)
    this.#running.clear()
  }
}
