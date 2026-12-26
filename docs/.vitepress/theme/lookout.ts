import { Chip, Slider, Toggle } from '@thermur/kit'
import { type Ref, defineComponent, h, ref } from 'vue'

import { useStage } from '../lib/canvas/mount.ts'
import type { Readout } from '../lib/lookout/drawing.ts'
import type { Playing } from '../lib/lookout/flight.ts'
import { DRONES, played, spoken } from '../lib/lookout/flocks.ts'
import { LookoutStage } from '../lib/lookout/stage.ts'

/**
 * The boxes each reading of a `Readout` is written into, before the page
 * mounts them.
 */
type Boxes = Record<keyof Readout, Ref<HTMLElement | undefined>>

/**
 * The share of the slider's track the plan's default size sits at.
 */
const SHARE = `${(100 * (DRONES.value - DRONES.min)) / (DRONES.max - DRONES.min)}%`

/**
 * The line beside the fire button, naming why a press leaves the flight as it
 * was.
 */
const UNFELT =
  'The flame is only a picture. The flock reads no heat yet, so it flies the same with the fire set or not.'

/**
 * Draws the header holding the slider that sets the flock's size at `size`,
 * its default marked on the track, flying the size let go through `fly`, and
 * the button that sets the fire beneath the flock at `fire`, flying the flock
 * again through `fly` at each press.
 */
const bar = (fire: Ref<boolean>, size: Ref<number>, fly: (count: number, burning?: boolean) => Promise<void>) =>
  h('div', { class: 'lookout-bar' }, [
    h('span', { class: 'lookout-size' }, [
      h('span', { 'aria-hidden': 'true', class: 'kit-slider-label' }, 'Drones'),
      h('span', { class: 'lookout-track' }, [
        h(Slider, {
          label: 'Drones in the flock',
          max: DRONES.max,
          min: DRONES.min,
          spoken,
          step: DRONES.step,
          stops: DRONES.stops,
          value: size.value,
          onChange: (count: number) => {
            size.value = count
          },
          onCommit: fly
        }),
        h('span', { 'aria-hidden': 'true', class: 'lookout-default', style: { left: SHARE } })
      ])
    ]),
    h(
      Toggle,
      {
        'aria-describedby': 'lookout-fire-note',
        class: 'lookout-fire',
        label: 'Fire beneath the flock',
        onChange: (burning: boolean) => fly(size.value, burning),
        pressed: fire.value
      },
      { default: () => 'Fire' }
    ),
    h('span', { class: 'lookout-note', id: 'lookout-fire-note' }, UNFELT)
  ])

/**
 * Draws the chips the Lookout reads the drone count, the time flown, the
 * polarization, and the number of groups into.
 */
const chips = (boxes: Boxes) =>
  h('div', { class: 'lookout-chips' }, [
    h(Chip, { name: 'Drones', shape: '3,000', value: boxes.drones }),
    h(Chip, { name: 'Time', shape: '120.0 s', value: boxes.time }),
    h(Chip, { name: 'Polarization', shape: '0.00', value: boxes.polarization }),
    h(Chip, { name: 'Groups', shape: '000', value: boxes.groups })
  ])

/**
 * Makes the box each reading is written into, empty until the page mounts it.
 */
const emptyBoxes = (): Boxes => ({
  drones: ref<HTMLElement>(),
  groups: ref<HTMLElement>(),
  polarization: ref<HTMLElement>(),
  time: ref<HTMLElement>()
})

/**
 * Reads the mounted boxes as the readout the Lookout writes into.
 */
const readout = (boxes: Boxes): Readout => ({
  drones: boxes.drones.value!,
  groups: boxes.groups.value!,
  polarization: boxes.polarization.value!,
  time: boxes.time.value!
})

/**
 * Plays `playing` on `stage`, building the stage in `box` for the first
 * flight, and returns it.
 */
const staged = (box: HTMLElement, boxes: Boxes, playing: Playing, stage?: LookoutStage): LookoutStage => {
  if (!stage) return new LookoutStage(box, playing, readout(boxes))
  stage.play(playing)
  return stage
}

/**
 * The Lookout: a flight of the composite seen from the side, beneath a header
 * holding the slider that sets the flock's size, its default marked on the
 * track, and beside the flight the drone count, the time flown, the
 * polarization, and the number of groups, read as the flight plays. A size let
 * go flies the flight again from the same seed, in the page, or through the
 * package's graph where `thermur watch` opened the page, canceling the request
 * for an earlier flight. A button in the header sets the fire beneath the
 * flock, off to begin with, draws its flame over the hearth, and flies the
 * flight again from the same seed at each press. A size or a fire the package refuses leaves the flight playing,
 * the slider and the button back as they were. A change that fails before any
 * flight has played requests the default flight once more.
 */
export default defineComponent({
  name: 'LookoutFlight',
  setup() {
    const size = ref<number>(DRONES.value)
    const boxes = emptyBoxes()
    const fire = ref(false)
    let request: AbortController | undefined
    let flown = DRONES.value
    let lit = false
    let drawing: LookoutStage | undefined
    let served: string | null = null
    let show: ((playing: Playing, burning: boolean) => void) | null = null
    const host = useStage(box => {
      served = new URLSearchParams(window.location.search).get('flight')
      show = (playing, burning) => {
        drawing = staged(box, boxes, playing, drawing)
        drawing.burn(burning)
      }
      void fly(size.value)
      return {
        destroy: () => {
          request?.abort()
          show = null
          drawing?.destroy()
        }
      }
    })
    const fly = async (count: number, burning = fire.value, again = request !== undefined): Promise<void> => {
      request?.abort()
      request = new AbortController()
      const { signal } = request
      size.value = count
      fire.value = burning
      try {
        const playing = await played(count, served, burning, signal)
        if (signal.aborted) return
        flown = count
        lit = burning
        show?.(playing, burning)
      } catch {
        if (signal.aborted) return
        size.value = flown
        fire.value = lit
        if (!drawing && again) await fly(flown, lit, false)
      }
    }
    return () =>
      h('figure', { class: 'lookout' }, [
        bar(fire, size, fly),
        h('div', { class: 'lookout-flight' }, [h('div', { class: 'lookout-stage', ref: host }), chips(boxes)])
      ])
  }
})
