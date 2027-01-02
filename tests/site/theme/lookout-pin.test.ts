// @vitest-environment happy-dom
import { type DOMWrapper, type VueWrapper, flushPromises } from '@vue/test-utils'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { PLUME, type Plume, UPRIGHT, type View, dragged, shaped } from '../../../docs/.vitepress/lib/lookout/crest.ts'
import { DRONES } from '../../../docs/.vitepress/lib/lookout/flocks.ts'
import { VIEW, fired, lit, mounted, stood, watched } from '../common/bench.ts'
import { WATCHED } from '../common/lookout.ts'

/**
 * Mounts the Lookout over the fire it opens on, the diamond standing over the
 * plume a fire opens in.
 */
async function burning(): Promise<{ pin: DOMWrapper<HTMLElement>; widget: VueWrapper }> {
  const { widget } = await mounted()
  return { pin: widget.find<HTMLElement>('.lookout-pin'), widget }
}

/**
 * Presses `key` on the diamond, with Shift held where `shiftKey` holds, and
 * returns whether the diamond took the key over from the browser.
 */
async function nudged(widget: VueWrapper, key: string, shiftKey = false): Promise<boolean> {
  const pressed = new KeyboardEvent('keydown', { bubbles: true, cancelable: true, key, shiftKey })
  widget.get('.lookout-pin').element.dispatchEvent(pressed)
  await flushPromises()
  return pressed.defaultPrevented
}

/**
 * Presses the plane at the pixels `x` and `y` and waits for what the press
 * sets.
 */
async function placed(widget: VueWrapper, x: number, y: number): Promise<void> {
  await widget.get('.lookout-stage').trigger('click', { clientX: x, clientY: y })
  await flushPromises()
}

/**
 * Reads the plume the diamond speaks, its height in meters and its lean in
 * degrees.
 */
const spoken = (widget: VueWrapper): string | undefined => widget.get('.lookout-pin').attributes('aria-valuetext')

/**
 * Writes the height and the lean of `plume` as the diamond speaks them over
 * the flock the Lookout opens on, or on the plane `view` where one is given.
 */
function said(plume: Plume, view: View = VIEW): string {
  const { height_m, lean_deg } = shaped(plume, view)
  return `${height_m} meters high, leaning ${lean_deg} degrees`
}

afterEach(() => {
  window.history.replaceState(null, '', '/')
  vi.unstubAllGlobals()
})

describe('the Lookout’s plane', () => {
  it('shows no diamond over a hearth in clear air', async () => {
    const { widget } = await mounted()
    await fired(widget)
    expect(widget.find('.lookout-pin').exists()).toBe(false)
    expect(widget.get('.lookout-hearth').text()).toBe('Hearth (0, 0) · Clear air')
    expect(widget.get('.lookout-stage').attributes('aria-label')).toBe('The flock seen from the side, in clear air')
  })

  it('stands the diamond at its shares of the sky over the fire the Lookout opens on', async () => {
    const { pin, widget } = await burning()
    const { height_m, lean_deg, x, y } = stood(PLUME)
    const { left, top } = pin.element.style
    expect([left, top].map(side => Number(side.replace('px', '')))).toEqual(
      [x, y].map(at => expect.closeTo(at, 5) as unknown)
    )
    expect(pin.text()).toBe(`${height_m} m · +${lean_deg}°`)
    expect(widget.get('.lookout-hearth').text()).toBe('Hearth (0, 0) · Anchored')
    expect(widget.get('.lookout-stage').attributes('aria-label')).toMatch(/over a fire set at the hearth$/u)
  })

  it('sets the fire and stands the diamond where the plane is pressed in clear air', async () => {
    const { asked, widget } = await watched()
    await fired(widget)
    await placed(widget, 700, 300)
    const burnt = `/flight?drones=${DRONES.start}&fire=1`
    expect(asked).toEqual([burnt, `/flight?drones=${DRONES.start}`, burnt])
    expect([lit(widget), spoken(widget)]).toEqual([true, said(dragged(PLUME, WATCHED, 700, 300), WATCHED)])
  })

  it('moves the diamond of a set fire where the plane is pressed, the flight left playing', async () => {
    const { asked, widget } = await watched()
    await placed(widget, 500, 400)
    expect(asked).toHaveLength(1)
    expect(spoken(widget)).toBe(said(dragged(PLUME, WATCHED, 500, 400), WATCHED))
  })

  it('broadens the plume as its diamond is pressed farther east of the hearth', async () => {
    const { widget } = await burning()
    const open = stood(PLUME)
    await placed(widget, 1000, open.y)
    const pressed = stood(dragged(PLUME, VIEW, 1000, open.y))
    expect(widget.findAll('.lookout-shaper .lookout-value')[1]!.text()).toBe(`${pressed.breadth_m} m`)
    expect(pressed.breadth_m).toBeGreaterThan(open.breadth_m)
  })
})

describe('the Lookout’s diamond', () => {
  it('names itself a slider of the plume’s height, speaking its height and its lean', async () => {
    const { pin } = await burning()
    expect(pin.attributes()).toMatchObject({
      'aria-label': 'Plume crest',
      'aria-orientation': 'vertical',
      'aria-valuenow': String(stood(PLUME).height_m),
      'aria-valuetext': said(PLUME),
      role: 'slider',
      tabindex: '0'
    })
  })

  it('follows a pointer it has captured, and no other', async () => {
    const { pin, widget } = await burning()
    const moved = async (pointerId: number): Promise<void> => {
      await pin.trigger('pointermove', { clientX: 700, clientY: 300, pointerId })
      await flushPromises()
    }
    await moved(1)
    expect(spoken(widget)).toBe(said(PLUME))
    await pin.trigger('pointerdown', { pointerId: 1 })
    await moved(2)
    expect(spoken(widget)).toBe(said(PLUME))
    await moved(1)
    expect(spoken(widget)).toBe(said(dragged(PLUME, VIEW, 700, 300)))
  })

  it('reads the pointer’s place from inside the plane’s border', async () => {
    const { pin, widget } = await burning()
    const field = widget.get<HTMLElement>('.lookout-field').element
    Object.defineProperties(field, { clientLeft: { value: 12 }, clientTop: { value: 8 } })
    vi.spyOn(field, 'getBoundingClientRect').mockReturnValue({ left: 40, top: 20 } as DOMRect)
    await pin.trigger('pointerdown', { pointerId: 1 })
    await pin.trigger('pointermove', { clientX: 752, clientY: 328, pointerId: 1 })
    await flushPromises()
    expect(spoken(widget)).toBe(said(dragged(PLUME, VIEW, 700, 300)))
  })

  it.each([
    { left: true, where: 'west of the hearth', x: 400, y: 300 },
    { left: false, where: 'east of the hearth', x: 800, y: 300 },
    { left: true, where: 'by the plane’s east edge', x: 1150, y: 100 },
    { left: false, where: 'by the plane’s west edge', x: 60, y: 300 }
  ])('hangs its tag on its left side $where: $left', async ({ left, x, y }) => {
    const { widget } = await burning()
    await placed(widget, x, y)
    expect(widget.get('.lookout-pin').classes('lookout-pin-left')).toBe(left)
  })
})

describe('the Lookout’s diamond under the keyboard', () => {
  it.each([
    { across: 0, down: -0.03, key: 'ArrowUp', shiftKey: false },
    { across: 0, down: 0.03, key: 'ArrowDown', shiftKey: false },
    { across: 0.03, down: 0, key: 'ArrowRight', shiftKey: false },
    { across: -0.03, down: 0, key: 'ArrowLeft', shiftKey: false },
    { across: 0, down: -0.08, key: 'ArrowUp', shiftKey: true },
    { across: -0.08, down: 0, key: 'ArrowLeft', shiftKey: true }
  ])(
    'moves the diamond $across of the sky east and $down of it down at $key, Shift held: $shiftKey',
    async ({ across, down, key, shiftKey }) => {
      const { widget } = await burning()
      expect(await nudged(widget, key, shiftKey)).toBe(true)
      expect(spoken(widget)).toBe(said({ ...PLUME, across: PLUME.across + across, down: PLUME.down + down }))
    }
  )

  it.each([
    { edge: 'top', key: 'ArrowUp', x: 600, y: -500 },
    { edge: 'ground', key: 'ArrowDown', x: 600, y: 5000 },
    { edge: 'east edge', key: 'ArrowRight', x: 5000, y: 300 },
    { edge: 'west edge', key: 'ArrowLeft', x: -500, y: 300 }
  ])('holds a diamond standing at the sky’s $edge there against $key', async ({ key, x, y }) => {
    const { widget } = await burning()
    await placed(widget, x, y)
    const before = spoken(widget)
    await nudged(widget, key)
    expect([before, spoken(widget)]).toEqual(Array.from({ length: 2 }, () => said(dragged(PLUME, VIEW, x, y))))
  })

  it('stands the plume upright over the hearth at Home', async () => {
    const { widget } = await burning()
    await nudged(widget, 'ArrowUp', true)
    expect(await nudged(widget, 'Home')).toBe(true)
    expect(spoken(widget)).toBe(said(UPRIGHT))
  })

  it('leaves any other key to the browser', async () => {
    const { widget } = await burning()
    expect(await nudged(widget, 'Tab')).toBe(false)
    expect(spoken(widget)).toBe(said(PLUME))
  })
})
