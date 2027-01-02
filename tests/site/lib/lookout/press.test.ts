// @vitest-environment happy-dom
import { pause } from '@thermur/kit'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { Presses } from '../../../../docs/.vitepress/lib/lookout/press.ts'
import { browser } from '../../common/browser.ts'

/**
 * The box a key's flood spreads in.
 */
const BED = '<span class="lookout-flood"></span>'

/**
 * One key of each kind the bench carries, as the bench draws it: the capsule
 * that sets the fire, a switch, the key that flies the flight again, and two
 * speeds over the thumb that slides under them.
 */
const KEYS = {
  fire: `<button aria-pressed="false" data-press="fire" id="fire">${BED}<svg class="lookout-mark"></svg></button>`,
  pace:
    '<div data-press="pace" id="pace"><span class="kit-radios-thumb"></span>' +
    '<label data-state="checked" id="speed"><span id="words">2×</span><input type="radio"></label>' +
    '<label id="faster"><input type="radio"></label></div>',
  replay: `<button data-press="replay" id="replay">${BED}<svg class="lookout-mark"></svg></button>`,
  switch: `<button aria-pressed="false" data-press="switch" id="switch">${BED}<i class="lookout-mark"></i></button>`
} as const

/**
 * Writes `html` into the page over the stand-in browser, its motion standing
 * still for a reader who prefers reduced motion.
 */
function benched(html: string, reduced = false): Presses {
  browser(reduced)
  document.body.innerHTML = html
  return new Presses()
}

/**
 * Clicks what `selector` finds and waits for `presses` to answer every click
 * the press sends, the press leaving its key on where `on` holds.
 */
async function pressed(presses: Presses, selector: string, on?: boolean): Promise<void> {
  const target = document.querySelector(selector)!
  const answers: Promise<void>[] = []
  const answer = (event: Event): void => void answers.push(presses.answer(event))
  document.body.addEventListener('click', answer)
  target.dispatchEvent(new MouseEvent('click', { bubbles: true }))
  document.body.removeEventListener('click', answer)
  if (on !== undefined) target.setAttribute('aria-pressed', String(on))
  await Promise.all(answers)
}

/**
 * Counts the animations still playing on what `selector` finds.
 */
const playing = (selector: string): number => document.querySelector(selector)!.getAnimations().length

/**
 * Reads the frames of the first animation playing on what `selector` finds.
 */
const framed = (selector: string): Keyframe[] =>
  (document.querySelector(selector)!.getAnimations()[0]!.effect as KeyframeEffect).getKeyframes()

/**
 * Reads the first frame of the animation playing on what `selector` finds.
 */
const opening = (selector: string): Keyframe => framed(selector)[0]!

/**
 * Stands what `selector` finds `left` pixels along its row, `width` pixels
 * across.
 */
const rowed = (selector: string, left: number, width = 0): void => {
  Object.defineProperties(document.querySelector(selector)!, {
    offsetLeft: { configurable: true, value: left },
    offsetWidth: { configurable: true, value: width }
  })
}

/**
 * Lists the floods spread across the page.
 */
const floods = (): HTMLElement[] => [...document.querySelectorAll<HTMLElement>('.lookout-flood > i')]

/**
 * Stands what `selector` finds at `box` on the page.
 */
const placing = (selector: string, box: Partial<DOMRect>): void => {
  vi.spyOn(document.querySelector(selector)!, 'getBoundingClientRect').mockReturnValue(box as DOMRect)
}

afterEach(() => {
  delete document.documentElement.dataset.paused
})

describe('Presses', () => {
  it.each([
    { flooded: 1, key: '#fire', kind: 'fire', left: 'on', mark: '#fire svg', on: true },
    { flooded: 1, key: '#fire', kind: 'fire', left: 'off', mark: '#fire svg', on: false },
    { flooded: 1, key: '#replay', kind: 'replay', left: 'as it was', mark: '#replay svg', on: undefined },
    { flooded: 1, key: '#switch', kind: 'switch', left: 'on', mark: '#switch i', on: true },
    { flooded: 0, key: '#switch', kind: 'switch', left: 'off', mark: '#switch i', on: false }
  ] as const)(
    'squashes a $kind key left $left and plays on its mark, spreading $flooded flood',
    async ({ flooded, key, kind, mark, on }) => {
      const presses = benched(KEYS[kind])
      await pressed(presses, key, on)
      expect([playing(key), playing(mark), floods().length]).toEqual([1, 1, flooded])
      presses.clear()
    }
  )

  it.each([
    { on: true, rotate: '-200deg' },
    { on: false, rotate: '200deg' }
  ])('turns the fire’s bead over the way it crossed, the press read once the page shows it at $on', async row => {
    const presses = benched(KEYS.fire)
    await pressed(presses, '#fire', row.on)
    expect(opening('#fire svg').rotate).toBe(row.rotate)
    presses.clear()
  })
})

describe('Presses on the speeds', () => {
  it('answers a speed at the click of its radio, on its label and the thumb beneath, with no flood', async () => {
    const presses = benched(KEYS.pace)
    rowed('#speed', 120, 110)
    await pressed(presses, '#speed input')
    expect([playing('#speed'), playing('.kit-radios-thumb'), playing('#pace')]).toEqual([2, 1, 0])
    presses.clear()
  })

  it('answers a press of a speed’s words once, at the click its radio sends after them', async () => {
    const animated = vi.spyOn(Element.prototype, 'animate')
    const presses = benched(KEYS.pace)
    rowed('#speed', 120, 110)
    await pressed(presses, '#words')
    expect([animated.mock.calls.length, playing('#speed'), playing('.kit-radios-thumb')]).toEqual([3, 2, 1])
    presses.clear()
  })

  it.each([
    { selector: '#aside', why: 'a part of the page that is no key' },
    { selector: '#other', why: 'a key of a kind the bench does not carry' }
  ])('plays nothing at a click on $why', async ({ selector }) => {
    const animated = vi.spyOn(Element.prototype, 'animate')
    const presses = benched(`${KEYS.pace}<p id="aside"></p><button data-press="other" id="other"></button>`)
    await pressed(presses, selector)
    expect(animated).not.toHaveBeenCalled()
  })
})

describe('Presses’ pour between the speeds', () => {
  it.each([
    { from: 3, lefts: ['3px', '3px', '125px', '118px', '120px'], way: 'east' },
    { from: 237, lefts: ['237px', '147.5px', '115px', '122px', '120px'], way: 'west' }
  ])(
    'pours the thumb $way from the speed before, stretched across the way and settling under the speed pressed',
    async ({ from, lefts }) => {
      const presses = benched(KEYS.pace)
      rowed('.kit-radios-thumb', from)
      rowed('#speed', 120, 110)
      await pressed(presses, '#speed input')
      const frames = framed('.kit-radios-thumb')
      expect(frames.map(frame => frame['left'])).toEqual(lefts)
      expect(frames[1]!['width']).toBe(`${Math.abs(120 - from) + 82.5}px`)
      presses.clear()
    }
  )

  it('pours nothing at a press of the speed the thumb stands under', async () => {
    const presses = benched(KEYS.pace)
    await pressed(presses, '#speed input')
    expect([playing('#speed'), playing('.kit-radios-thumb')]).toEqual([1, 0])
    presses.clear()
  })

  it('ends the pour and the words of the speed before at a press of another speed', async () => {
    const presses = benched(KEYS.pace)
    rowed('#speed', 120, 110)
    rowed('#faster', 240, 110)
    await pressed(presses, '#speed input')
    await pressed(presses, '#faster input')
    expect([playing('#speed'), playing('#faster'), playing('.kit-radios-thumb')]).toEqual([0, 2, 1])
    presses.clear()
  })
})

describe('Presses’ flood', () => {
  it('centers a flood on the mark it spreads from, 2.2 of the key’s width across', async () => {
    const presses = benched(KEYS.fire)
    placing('#fire', { height: 40, left: 100, top: 50, width: 80 })
    placing('#fire svg', { height: 10, left: 150, top: 60, width: 10 })
    await pressed(presses, '#fire', true)
    const { height, left, top, width } = floods()[0]!.style
    expect([height, left, top, width].map(side => Number(side.replace('px', '')))).toEqual(
      [176, -33, -73, 176].map(pixels => expect.closeTo(pixels, 9) as unknown)
    )
    presses.clear()
  })

  it('takes a flood out of the page once it has spread', async () => {
    const presses = benched(KEYS.replay)
    await pressed(presses, '#replay')
    floods()[0]!.getAnimations()[0]!.finish()
    await Promise.resolve()
    expect(floods()).toEqual([])
    presses.clear()
  })
})

describe('Presses at a second press', () => {
  it('ends what an earlier press of the same key still plays', async () => {
    const presses = benched(KEYS.replay)
    await pressed(presses, '#replay')
    await pressed(presses, '#replay')
    expect([playing('#replay'), playing('#replay svg'), floods().length]).toEqual([1, 1, 1])
    presses.clear()
  })

  it('leaves another key’s reply playing', async () => {
    const presses = benched(KEYS.replay + KEYS.switch)
    await pressed(presses, '#replay')
    await pressed(presses, '#switch', true)
    expect([playing('#replay'), playing('#switch'), floods().length]).toEqual([1, 1, 2])
    presses.clear()
  })

  it('ends every reply and takes every flood out of the page once cleared', async () => {
    const presses = benched(KEYS.replay + KEYS.switch)
    await pressed(presses, '#replay')
    await pressed(presses, '#switch', true)
    presses.clear()
    await Promise.resolve()
    expect([playing('#replay'), playing('#switch'), floods().length]).toEqual([0, 0, 0])
  })
})

describe('Presses where motion stands still', () => {
  it('plays nothing for a reader who prefers reduced motion', async () => {
    const animated = vi.spyOn(Element.prototype, 'animate')
    const presses = benched(KEYS.fire, true)
    await pressed(presses, '#fire', true)
    expect([animated.mock.calls.length, floods().length]).toEqual([0, 0])
  })

  it('plays nothing while the page’s pause is on, ending what an earlier press still plays', async () => {
    const presses = benched(KEYS.fire)
    await pressed(presses, '#fire', true)
    pause(true)
    await pressed(presses, '#fire', false)
    expect([playing('#fire'), playing('#fire svg'), floods().length]).toEqual([0, 0, 0])
  })
})
