import { type Ref, computed, defineComponent, h, onBeforeUnmount, onMounted, ref } from 'vue'

import { UNNORMED }                               from '../lib/results/still-air.ts'
import { renderDesktopStage }                     from './results/desktop.ts'
import { renderCompanionChart, renderDock }       from './results/dock.ts'
import { renderMobileStage }                      from './results/mobile.ts'
import type { Reticle, StageActions, StageState } from './results/types.ts'

const motionHeld = (): boolean =>
  typeof window !== 'undefined'
  && (window.matchMedia('(prefers-reduced-motion: reduce)').matches
    || Object.hasOwn(document.documentElement.dataset, 'paused'))

const createSpring = (activeAxis: Ref<number>, springAxis: Ref<number>) => {
  let velocity = 0
  let rafId    = 0
  let lastTime = 0

  const step = (timestamp: number): void => {
    rafId        = 0
    const target = activeAxis.value
    if (motionHeld()) {
      springAxis.value = target
      velocity         = 0
      return
    }
    const dt = lastTime === 0 ? 1 / 60 : Math.min(0.04, (timestamp - lastTime) / 1000)
    lastTime = timestamp
    velocity = (velocity + (target - springAxis.value) * 200 * dt) * Math.exp(-22 * dt)
    springAxis.value += velocity * dt
    if (Math.abs(target - springAxis.value) < 0.002 && Math.abs(velocity) < 0.005) {
      springAxis.value = target
      velocity         = 0
      lastTime         = 0
    } else {
      rafId = requestAnimationFrame(step)
    }
  }

  const sync = (): void => {
    if (motionHeld()) {
      if (rafId) {
        cancelAnimationFrame(rafId)
        rafId = 0
      }
      springAxis.value = activeAxis.value
      velocity         = 0
      return
    }
    if (!rafId) {
      lastTime = 0
      rafId    = requestAnimationFrame(step)
    }
  }

  const stop = (): void => {
    if (rafId) cancelAnimationFrame(rafId)
  }

  return { stop, sync }
}

const renderHeader = (fixedOn: Ref<boolean>, pinnedSize: Ref<number | null>) =>
  h('header', { class: 'sb-head' }, [
    h('div', { class: 'sb-head-copy' }, [
      h('h3', 'Six flock sizes across seven shared metrics'),
      h('p', { class: 'sb-sub' }, 'Move across the titled axis pillars or glide near any ribbon to magnetically isolate its ±1 SE band against the 1.00× starling norm.')
    ]),
    h('div', { class: 'sb-controls' }, [
      h('button', {
        'aria-pressed' : String(fixedOn.value),
        'class'        : 'sb-toggle',
        'onClick'      : () => { fixedOn.value = !fixedOn.value },
        'type'         : 'button'
      }, fixedOn.value ? 'Fixed-speed on' : '+ Fixed-speed'),
      pinnedSize.value !== null && h('button', {
        class   : 'sb-toggle',
        onClick : () => { pinnedSize.value = null },
        type    : 'button'
      }, 'Show all 6')
    ])
  ])

const bindObservers = (
  rootRef: Ref<HTMLElement | undefined>,
  hostRef: Ref<HTMLElement | undefined>,
  width: Ref<number>,
  scrollOffset: Ref<number>,
  spring: { stop: () => void, sync: () => void }
): void => {
  let resizeObs: ResizeObserver | null  = null
  let pauseObs: MutationObserver | null = null

  const onScroll = (): void => {
    if (motionHeld() || !rootRef.value) {
      scrollOffset.value = 0
      return
    }
    const rect = rootRef.value.getBoundingClientRect()
    const view = window.innerHeight || 800
    scrollOffset.value = Math.max(-1, Math.min(1, (rect.top + rect.height / 2 - view / 2) / view))
  }

  onMounted(() => {
    if (hostRef.value) {
      const measure = (): void => {
        const measured = hostRef.value?.clientWidth ?? 688
        if (measured > 120) width.value = Math.round(measured)
      }
      measure()
      resizeObs = new ResizeObserver(measure)
      resizeObs.observe(hostRef.value)
    }
    window.addEventListener('scroll', onScroll, { passive: true })
    pauseObs = new MutationObserver(() => {
      if (motionHeld()) {
        scrollOffset.value = 0
        spring.sync()
      }
    })
    pauseObs.observe(document.documentElement, { attributeFilter: ['data-paused'], attributes: true })
  })

  onBeforeUnmount(() => {
    resizeObs?.disconnect()
    pauseObs?.disconnect()
    window.removeEventListener('scroll', onScroll)
    spring.stop()
  })
}

const renderShell = (
  rootRef: Ref<HTMLElement | undefined>,
  hostRef: Ref<HTMLElement | undefined>,
  fixedOn: Ref<boolean>,
  pinnedSize: Ref<number | null>,
  state: StageState,
  actions: StageActions
) => h('section', { class: 'sb-shell', ref: rootRef }, [
  h('div', { class: 'sb' }, [
    renderHeader(fixedOn, pinnedSize),
    h('div', { class: 'sb-frame' }, [
      h('div', { class: 'sb-canvas' }, [
        h('div', { class: 'sb-svg-host', ref: hostRef }, [
          state.width < 620 ? renderMobileStage(state, actions) : renderDesktopStage(state, actions)
        ])
      ]),
      renderDock(state, actions)
    ]),
    h('div', { class: 'sb-unnormed' }, UNNORMED.map((stat, index) =>
      renderCompanionChart(stat, index, state.activeSize, actions)))
  ])
])

/**
 * Integrated axis-pillar scaling widget for The Flock in Still Air: plots all
 * seven normed statistics across six flock sizes over their starling norms on a
 * shared logarithmic canvas with a spring column spotlight, magnetic 2D ribbon
 * proximity reticle, gentle scroll-layer depth parallax, docked six-flock
 * bar-gauge readout, and synchronized companion charts for group speed and
 * radio connectivity.
 */
export default defineComponent({
  name: 'ResultsScaling',
  setup() {
    const rootRef      = ref<HTMLElement>()
    const hostRef      = ref<HTMLElement>()
    const width        = ref(688)
    const dockHover    = ref<number | null>(null)
    const ribbonHover  = ref<number | null>(null)
    const pinnedSize   = ref<number | null>(null)
    const activeAxis   = ref(2)
    const fixedOn      = ref(false)
    const springAxis   = ref(2)
    const reticle      = ref<Reticle>({ active: false, sIdx: 0, x: 0, y: 0 })
    const scrollOffset = ref(0)
    const activeSize   = computed(() => dockHover.value ?? ribbonHover.value ?? pinnedSize.value)
    const spring       = createSpring(activeAxis, springAxis)

    bindObservers(rootRef, hostRef, width, scrollOffset, spring)

    const selectAxis = (index: number): void => { activeAxis.value = index; spring.sync() }
    const togglePin  = (index: number): void => { pinnedSize.value = pinnedSize.value === index ? null : index }
    const actions: StageActions = {
      onAxisChange   : selectAxis,
      onHoverSize    : (index: number | null) => { dockHover.value = index },
      onPointerLeave : () => { ribbonHover.value = null; reticle.value = { active: false, sIdx: 0, x: 0, y: 0 } },
      onPointerMove  : (nextReticle, hovered, nearestAxis) => {
        if (activeAxis.value !== nearestAxis) selectAxis(nearestAxis)
        ribbonHover.value = hovered
        reticle.value     = nextReticle
      },
      onStageClick   : () => { if (ribbonHover.value !== null) togglePin(ribbonHover.value) },
      onTogglePin    : togglePin
    }

    return () => renderShell(rootRef, hostRef, fixedOn, pinnedSize, {
      activeAxis   : activeAxis.value,
      activeSize   : activeSize.value,
      fixedOn      : fixedOn.value,
      pinnedSize   : pinnedSize.value,
      reticle      : reticle.value,
      scrollOffset : scrollOffset.value,
      springAxis   : springAxis.value,
      width        : width.value
    }, actions)
  }
})
