import { Frames, still } from '@thermur/kit'
import { type Ref, type VNode, computed, defineComponent, h, onBeforeUnmount, onMounted, ref, watch } from 'vue'

import { frameAt, peakTime, pulseProfile } from '../lib/escape/data.ts'
import { type LayerFocus, drawEscapeCanvas } from '../lib/escape/drawing.ts'
import { DURATION_S, SPEEDS, type SpeedRecord, rowFor } from '../lib/escape/sweep.ts'
import { renderKeyHud } from './escape-hud.ts'
import { renderHeader, renderPulseBand, renderSparkStrip } from './escape-parts.ts'

/**
 * Reactive state owned by one mounted escape elevation deck.
 */
interface DeckState {
  canvasRef: Ref<HTMLCanvasElement | undefined>
  focusLayer: Ref<LayerFocus>
  hoverCol: Ref<number | null>
  keyHover: Ref<boolean>
  keyPin: Ref<boolean>
  playing: Ref<boolean>
  pulseHover: Ref<{ active: number; pct: number; t: number } | null>
  speed: Ref<number>
  time: Ref<number>
  wrapRef: Ref<HTMLElement | undefined>
}

/**
 * The seconds of recorded flight played in each second of wall time.
 */
const PLAYBACK = 6
/**
 * The approach speed the view opens on, the slowest at which any drone of the
 * recorded fire flight is alarmed or firing.
 */
const openingSpeed = SPEEDS.find(speed => pulseProfile(speed).some(sample => sample.v > 0)) ?? SPEEDS[0]!

/**
 * Renders the `KEY` legend over the sky, writing its hover and pin state back.
 */
function deckKeyHud(state: DeckState): VNode {
  return renderKeyHud({
    focusLayer: state.focusLayer.value,
    frame: frameAt(state.speed.value, state.time.value),
    keyOpen: state.keyHover.value || state.keyPin.value,
    onFocus: layer => {
      state.focusLayer.value = layer
    },
    onHover: open => {
      state.keyHover.value = open
      if (!open && !state.keyPin.value) state.focusLayer.value = 'all'
    },
    onPin: () => {
      state.keyPin.value = !state.keyPin.value
      if (!state.keyPin.value) state.focusLayer.value = 'all'
    },
    onToggle: layer => {
      state.focusLayer.value = state.focusLayer.value === layer ? 'all' : layer
    }
  })
}

/**
 * Renders the pulse band, wiring its slider to the playback state.
 */
function deckPulseBand(spec: SpeedRecord, state: DeckState): VNode {
  return renderPulseBand({
    onKey: event => handlePulseKey(event, state.playing, state.time),
    onLeave: () => {
      state.pulseHover.value = null
    },
    onScrub: (element, clientX, commit) => scrubPulse(state, element, clientX, commit),
    profile: pulseProfile(state.speed.value),
    pulse: state.pulseHover.value,
    spec,
    time: state.time.value
  })
}

/**
 * Handles keyboard scrubbing on the wave-pulse slider.
 */
function handlePulseKey(event: KeyboardEvent, playing: Ref<boolean>, time: Ref<number>): void {
  const step = event.shiftKey ? 10 : 2
  if (event.key === 'ArrowLeft') {
    event.preventDefault()
    playing.value = false
    time.value = Math.max(0, time.value - step)
  } else if (event.key === 'ArrowRight') {
    event.preventDefault()
    playing.value = false
    time.value = Math.min(DURATION_S, time.value + step)
  } else if (event.key === 'Home') {
    event.preventDefault()
    playing.value = false
    time.value = 0
  } else if (event.key === 'End') {
    event.preventDefault()
    playing.value = false
    time.value = DURATION_S
  }
}

/**
 * Attaches the kit frame loop, observers, and Escape key listener.
 */
function mountObservers(
  wrap: HTMLElement | undefined,
  playing: Ref<boolean>,
  time: Ref<number>,
  paint: () => void,
  onEsc: () => void
): { destroy: () => void; sync: () => void } {
  let visible = true
  const onKey = (event: KeyboardEvent) => {
    if (event.key === 'Escape') onEsc()
  }
  const loop = new Frames(
    seconds => {
      if (playing.value && !still()) time.value = (time.value + Math.min(0.05, seconds) * PLAYBACK) % DURATION_S
      paint()
    },
    () => {
      paint()
      sync()
    }
  )
  const sync = () => loop.run(visible && playing.value)
  window.addEventListener('keydown', onKey)

  const resize = wrap === undefined || typeof ResizeObserver === 'undefined' ? undefined : new ResizeObserver(paint)
  if (wrap !== undefined) resize?.observe(wrap)
  const intersection =
    wrap === undefined || typeof IntersectionObserver === 'undefined'
      ? undefined
      : new IntersectionObserver(entries => {
          visible = entries.at(-1)?.isIntersecting ?? true
          sync()
        })
  if (wrap !== undefined) intersection?.observe(wrap)
  const mutation = typeof MutationObserver === 'undefined' ? undefined : new MutationObserver(paint)
  mutation?.observe(document.documentElement, { attributeFilter: ['class'] })
  sync()

  return {
    destroy: () => {
      loop.destroy()
      window.removeEventListener('keydown', onKey)
      resize?.disconnect()
      intersection?.disconnect()
      mutation?.disconnect()
    },
    sync
  }
}

/**
 * Updates hover readout and optionally scrubs playback to `clientX`.
 */
function scrubPulse(state: DeckState, element: HTMLElement, clientX: number, commit: boolean): void {
  const rect = element.getBoundingClientRect()
  if (rect.width <= 0) return
  const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width))
  const sec = ratio * DURATION_S
  const snap = frameAt(state.speed.value, sec)
  state.pulseHover.value = {
    active: snap.alarmed + snap.firing,
    pct: Math.max(8, Math.min(92, ratio * 100)),
    t: sec
  }
  if (commit) {
    state.playing.value = false
    state.time.value = sec
  }
}

/**
 * Renders the whole escape elevation deck from reactive state.
 */
function renderDeck(state: DeckState): VNode {
  const spec = rowFor(state.speed.value)
  return h('figure', { 'aria-label': 'Fire escape cross-section', class: 'escape-frame' }, [
    h('div', { class: 'escape-deck' }, [
      renderHeader(
        state.speed.value,
        state.playing.value,
        next => {
          state.speed.value = next
          state.time.value = peakTime(next)
        },
        () => {
          state.playing.value = !state.playing.value
        }
      ),
      h('div', { class: 'escape-plate' }, [
        h('div', { class: 'escape-sky-wrap', ref: state.wrapRef }, [
          h('canvas', {
            'aria-label': 'Side view of the fire flight and the thermal-only control',
            class: 'escape-canvas',
            ref: state.canvasRef,
            role: 'img'
          }),
          deckKeyHud(state)
        ]),
        deckPulseBand(spec, state)
      ]),
      renderSparkStrip(spec, SPEEDS.indexOf(state.speed.value), state.hoverCol.value, col => {
        state.hoverCol.value = col
      })
    ])
  ])
}

/**
 * Interactive side view of the recorded flights for *The Escape From Fire*.
 */
export default defineComponent({
  name: 'ResultsEscape',
  setup() {
    const state: DeckState = {
      canvasRef: ref<HTMLCanvasElement>(),
      focusLayer: ref<LayerFocus>('all'),
      hoverCol: ref<number | null>(null),
      keyHover: ref(false),
      keyPin: ref(false),
      playing: ref(true),
      pulseHover: ref<{ active: number; pct: number; t: number } | null>(null),
      speed: ref(openingSpeed),
      time: ref(peakTime(openingSpeed)),
      wrapRef: ref<HTMLElement>()
    }
    const frame = computed(() => frameAt(state.speed.value, state.time.value))
    const paint = () => {
      if (state.canvasRef.value !== undefined) {
        drawEscapeCanvas(
          state.canvasRef.value,
          frame.value,
          document.documentElement.classList.contains('dark'),
          state.focusLayer.value
        )
      }
    }

    let handles: { destroy: () => void; sync: () => void } | undefined
    onMounted(() => {
      paint()
      handles = mountObservers(state.wrapRef.value, state.playing, state.time, paint, () => {
        state.keyPin.value = false
        state.keyHover.value = false
        state.focusLayer.value = 'all'
      })
    })
    onBeforeUnmount(() => handles?.destroy())
    watch([state.speed, state.time, state.focusLayer], paint)
    watch(state.playing, () => handles?.sync())
    return () => renderDeck(state)
  }
})
