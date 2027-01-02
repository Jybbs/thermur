import { describe, expect, it } from 'vitest'

import motion from '../../../../docs/.vitepress/theme/styles/motion.css?raw'
import { computed } from '../../common/sheets.ts'

/**
 * The milliseconds each step of the fill takes at the reader's own pace.
 */
const TIMES = {
  '--th-fill-cool': 480,
  '--th-fill-cross': 620,
  '--th-fill-fade': 120,
  '--th-fill-flare': 60,
  '--th-fill-ink': 70,
  '--th-fill-turn': 10,
  '--th-fill-wait': 90
} as const
/**
 * The milliseconds each step of the fill takes under a press, which completes
 * the fill 80 ms into it, short of the turn, which takes none at any pace.
 */
const PRESS = {
  '--th-fill-press-cross': 60,
  '--th-fill-press-flare': 20,
  '--th-fill-press-ink': 20,
  '--th-fill-press-wait': 20
} as const

/**
 * The time a pressed key takes to squash and the time it takes to spring back.
 */
const KEY = { '--th-spring': '620ms', '--th-squash': '90ms' } as const

describe('a pressed key’s timings', () => {
  it.for(Object.entries(KEY))('sets %s at %s', ([property, time]) => {
    expect(computed('', property, ':root', motion)).toBe(time)
  })

  it.for(Object.keys(KEY))('sets %s to nothing for a reader who prefers reduced motion', property => {
    expect(computed('', property, ':root', motion, true)).toBe('0s')
  })

  it('springs past its end and settles on it', () => {
    const stops = computed('', '--th-spring-curve', ':root', motion)
      .replaceAll(/[^\d.,]/gu, '')
      .split(',')
      .map(Number)
    expect([stops[0], stops.at(-1)]).toEqual([0, 1])
    expect(Math.max(...stops)).toBeGreaterThan(1.1)
    expect(Math.min(...stops.slice(stops.indexOf(Math.max(...stops))))).toBeLessThan(1)
  })
})

describe('the fill’s timings', () => {
  it.for(Object.entries({ ...TIMES, ...PRESS }))('scales %s by the fill’s pace', ([property, time]) => {
    expect(computed('', property, ':root', motion)).toBe(`calc(${time}ms * 1)`)
  })

  it.for(Object.keys({ ...TIMES, ...PRESS }))(
    'sets %s to nothing for a reader who prefers reduced motion',
    property => {
      expect(computed('', property, ':root', motion, true)).toMatch(/\* 0\)$/u)
    }
  )

  it.for([false, true])('turns the ink at once under a press, where reduced motion is %s', reduced => {
    expect(computed('', '--th-fill-press-turn', ':root', motion, reduced)).toBe('0ms')
  })
})
