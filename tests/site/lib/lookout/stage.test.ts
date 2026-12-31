// @vitest-environment happy-dom
import { expect, it, vi } from 'vitest'

import { Flying } from '../../../../docs/.vitepress/lib/lookout/flying.ts'
import { LookoutStage } from '../../../../docs/.vitepress/lib/lookout/stage.ts'
import { type Browser, RELEASED, box, browser } from '../../common/browser.ts'
import { LOOK, logged } from '../../common/lookout.ts'

/**
 * Counts the curves of the flame's licks drawn on `stand`.
 */
const curves = (stand: Browser): number => stand.context['bezierCurveTo']?.mock.calls.length ?? 0

it('plays a flight, swaps in another at once, and leaves nothing held once destroyed', () => {
  const stand = browser()
  const { readings, report } = logged()
  const stage = new LookoutStage(box('lookout-stage'), new Flying(30, 0), report)
  stand.see(true)
  stand.frames.run(10, 50)
  expect(readings.at(-1)!.seconds).toBeGreaterThan(0)
  stage.play(new Flying(50, 0))
  expect(readings.at(-1)!.seconds).toBe(0)
  stand.frames.run(3)
  const built = stand.built()
  stand.frames.run(30)
  expect(stand.built()).toEqual(built)
  stage.destroy()
  expect(stand.held()).toEqual(RELEASED)
})

it('holds its view where another flight plays in a host its border makes larger than its canvas', () => {
  const stand = browser()
  const host = box('lookout-stage')
  vi.spyOn(host, 'getBoundingClientRect').mockReturnValue({ height: 318, width: 636 } as DOMRect)
  stand.resize(634, 316)
  const stage = new LookoutStage(host, new Flying(30, 0), logged().report)
  const labels = stand.context['fillText']!
  const fitted = [...labels.mock.calls]
  labels.mockClear()
  stage.play(new Flying(50, 0))
  expect(labels.mock.calls).toEqual(fitted)
  stage.destroy()
})

it('draws the look it is dressed in at once, on a page whose frames stand still', () => {
  const stand = browser(true)
  const stage = new LookoutStage(box('lookout-stage'), new Flying(30, 0), logged().report)
  expect(curves(stand)).toBe(0)
  stage.dress({ ...LOOK, lit: true })
  expect(curves(stand)).toBeGreaterThan(0)
  stage.destroy()
})
