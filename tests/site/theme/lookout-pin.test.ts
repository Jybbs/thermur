// @vitest-environment happy-dom
import { type DOMWrapper, type VueWrapper, flushPromises } from '@vue/test-utils'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { PLUME, type Plume } from '../../../docs/.vitepress/lib/lookout/blaze.ts'
import { SHAPE, crest, dragged } from '../../../docs/.vitepress/lib/lookout/crest.ts'
import { DRONES } from '../../../docs/.vitepress/lib/lookout/flocks.ts'
import { VIEW, fired, lit, mounted, slider, watched } from '../common/bench.ts'

/**
 * Mounts the Lookout over the fire it opens on, the diamond standing at the
 * crest of the plume a fire opens in.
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
 * Writes the height and the lean of `plume` as the diamond speaks them.
 */
const said = ({ height_m, lean_deg }: Plume): string => `${height_m} meters high, leaning ${lean_deg} degrees`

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

  it('stands the diamond at the crest of the plume over the fire the Lookout opens on', async () => {
    const { pin, widget } = await burning()
    const { x, y } = crest(PLUME, VIEW)
    const { left, top } = pin.element.style
    expect([left, top].map(side => Number(side.replace('px', '')))).toEqual(
      [x, y].map(at => expect.closeTo(at, 5) as unknown)
    )
    expect(pin.text()).toBe(`${PLUME.height_m} m · +${PLUME.lean_deg}°`)
    expect(widget.get('.lookout-hearth').text()).toBe('Hearth (0, 0) · Anchored')
    expect(widget.get('.lookout-stage').attributes('aria-label')).toMatch(/over a fire set at the hearth$/u)
  })

  it('sets the fire and stands the crest where the plane is pressed in clear air', async () => {
    const { asked, widget } = await watched()
    await fired(widget)
    await placed(widget, 700, 300)
    const burnt = `/flight?drones=${DRONES.start}&fire=1`
    expect(asked).toEqual([burnt, `/flight?drones=${DRONES.start}`, burnt])
    expect([lit(widget), spoken(widget)]).toEqual([true, said(dragged(PLUME, VIEW, 700, 300))])
  })

  it('moves the crest of a set fire where the plane is pressed, the flight left playing', async () => {
    const { asked, widget } = await watched()
    await placed(widget, 500, 400)
    expect(asked).toHaveLength(1)
    expect(spoken(widget)).toBe(said(dragged(PLUME, VIEW, 500, 400)))
  })
})

describe('the Lookout’s diamond', () => {
  it('names itself a slider of the plume’s height, speaking its height and its lean', async () => {
    const { pin } = await burning()
    expect(pin.attributes()).toMatchObject({
      'aria-label': 'Plume crest',
      'aria-orientation': 'vertical',
      'aria-valuenow': String(PLUME.height_m),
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
    { left: true, where: 'by the plane’s east edge', x: 1150, y: 100 }
  ])('hangs its tag on its left side $where: $left', async ({ left, x, y }) => {
    const { widget } = await burning()
    await placed(widget, x, y)
    expect(widget.get('.lookout-pin').classes('lookout-pin-left')).toBe(left)
  })
})

describe('the Lookout’s diamond under the keyboard', () => {
  it.each([
    { height_m: 25, key: 'ArrowUp', lean_deg: 0, shiftKey: false },
    { height_m: -25, key: 'ArrowDown', lean_deg: 0, shiftKey: false },
    { height_m: 0, key: 'ArrowRight', lean_deg: 1, shiftKey: false },
    { height_m: 0, key: 'ArrowLeft', lean_deg: -1, shiftKey: false },
    { height_m: 125, key: 'ArrowUp', lean_deg: 0, shiftKey: true },
    { height_m: 0, key: 'ArrowLeft', lean_deg: -5, shiftKey: true }
  ])(
    'moves the plume $height_m meters up and $lean_deg degrees east at $key, Shift held: $shiftKey',
    async ({ height_m, key, lean_deg, shiftKey }) => {
      const { widget } = await burning()
      expect(await nudged(widget, key, shiftKey)).toBe(true)
      expect(spoken(widget)).toBe(
        said({ ...PLUME, height_m: PLUME.height_m + height_m, lean_deg: PLUME.lean_deg + lean_deg })
      )
    }
  )

  it.each([
    { bound: 'max', key: 'ArrowUp', measure: 'height_m', name: 'Plume height' },
    { bound: 'min', key: 'ArrowDown', measure: 'height_m', name: 'Plume height' },
    { bound: 'max', key: 'ArrowRight', measure: 'lean_deg', name: 'Lateral lean' },
    { bound: 'min', key: 'ArrowLeft', measure: 'lean_deg', name: 'Lateral lean' }
  ] as const)('holds the plume at the $bound of its $measure against $key', async ({ bound, key, measure, name }) => {
    const { widget } = await burning()
    slider(widget, name).vm.$emit('change', SHAPE[measure][bound])
    await flushPromises()
    await nudged(widget, key)
    expect(spoken(widget)).toBe(said({ ...PLUME, [measure]: SHAPE[measure][bound] }))
  })

  it('returns the plume to the shape a fire opens in at Home', async () => {
    const { widget } = await burning()
    await nudged(widget, 'ArrowUp', true)
    expect(await nudged(widget, 'Home')).toBe(true)
    expect(spoken(widget)).toBe(said(PLUME))
  })

  it('leaves any other key to the browser', async () => {
    const { widget } = await burning()
    expect(await nudged(widget, 'Tab')).toBe(false)
    expect(spoken(widget)).toBe(said(PLUME))
  })
})
