import { Toggle, onMotion, still } from '@thermur/kit'
import {
  type Ref,
  type ShallowRef,
  computed,
  defineComponent,
  h,
  onBeforeUnmount,
  onMounted,
  ref,
  shallowRef,
  useId
} from 'vue'

import type { Capture } from '../lib/results/ribbons.ts'
import { createSpring } from '../lib/results/spring.ts'
import { SIZES, STATISTICS, UNNORMED, tallied } from '../lib/results/still-air.ts'
import { renderDesktopStage } from './results/desktop.ts'
import { renderCompanionChart, renderDock } from './results/dock.ts'
import { renderMobileStage } from './results/mobile.ts'
import type { StageActions, StageState } from './results/types.ts'

/**
 * The statistics whose norm was not measured on starlings, by name.
 */
const ELSEWHERE = STATISTICS.filter(stat => stat.system !== 'starlings')

/**
 * The widget width, in pixels, below which the stage turns vertical.
 */
const STACKED = 620

const SUMMARY = [
  'Each axis sets one statistic over its norm, so 1.00× is the norm’s own figure.',
  ...ELSEWHERE.map(stat => `The norm for ${stat.name.toLowerCase()} was measured on ${stat.system}.`),
  'A triangle marks a value past either end of the axis.'
].join(' ')

/**
 * The widget's heading, naming how many flock sizes the sweep flew and how many
 * normed statistics the stage draws.
 */
const HEADING = [tallied(SIZES.length, 'flock size'), 'across', tallied(STATISTICS.length, 'normed statistic')]
  .join(' ')
  .replace(/^./u, first => first.toUpperCase())

/**
 * Unpins the flock size, moving focus to the control toggle beside the pressed
 * button, which hides itself once no size is pinned.
 */
const showAll = (event: Event, pinnedSize: Ref<number | null>): void => {
  const beside = (event.currentTarget as HTMLElement).previousElementSibling as HTMLElement
  beside.focus()
  pinnedSize.value = null
}

const renderHeader = (fixedOn: Ref<boolean>, pinnedSize: Ref<number | null>) =>
  h('header', { class: 'sb-head' }, [
    h('div', { class: 'sb-head-copy' }, [h('h3', HEADING), h('p', { class: 'sb-sub' }, SUMMARY)]),
    h('div', { class: 'sb-controls' }, [
      h(
        Toggle,
        {
          class: 'sb-toggle sb-fixed',
          label: 'Control flights, dashed',
          onChange: (on: boolean) => (fixedOn.value = on),
          pressed: fixedOn.value
        },
        { default: () => 'Control' }
      ),
      SIZES.length > 1 &&
        h(
          'button',
          {
            class: 'sb-toggle sb-reset',
            disabled: pinnedSize.value === null,
            onClick: (event: Event) => showAll(event, pinnedSize),
            type: 'button'
          },
          `Show all ${SIZES.length}`
        )
    ])
  ])

const bindObservers = (
  rootRef: Ref<HTMLElement | undefined>,
  hostRef: Ref<HTMLElement | undefined>,
  width: Ref<number>,
  narrow: Ref<boolean>,
  scrollOffset: Ref<number>,
  spring: { stop: () => void; sync: () => void }
): void => {
  let resizing: ResizeObserver | undefined
  let release: (() => void) | undefined

  const onScroll = (): void => {
    if (still() || !rootRef.value) {
      scrollOffset.value = 0
      return
    }
    const rect = rootRef.value.getBoundingClientRect()
    const view = window.innerHeight || 800
    scrollOffset.value = Math.max(-1, Math.min(1, (rect.top + rect.height / 2 - view / 2) / view))
  }

  onMounted(() => {
    const measure = (): void => {
      const measured = hostRef.value?.clientWidth ?? 0
      if (measured > 120) width.value = Math.round(measured)
      const column = rootRef.value?.clientWidth ?? 0
      narrow.value = column > 0 && column < STACKED
    }
    measure()
    resizing = new ResizeObserver(measure)
    resizing.observe(hostRef.value!)
    window.addEventListener('scroll', onScroll, { passive: true })
    release = onMotion(() => {
      onScroll()
      spring.sync()
    })
  })

  onBeforeUnmount(() => {
    resizing?.disconnect()
    release?.()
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
) =>
  h('section', { class: 'sb-shell', ref: rootRef }, [
    h('div', { class: 'sb' }, [
      renderHeader(fixedOn, pinnedSize),
      h('div', { class: 'sb-frame' }, [
        h('div', { class: 'sb-canvas' }, [
          h('div', { class: 'sb-svg-host', ref: hostRef }, [
            state.narrow ? renderMobileStage(state, actions) : renderDesktopStage(state, actions)
          ])
        ]),
        renderDock(state, actions)
      ]),
      h(
        'div',
        { class: 'sb-unnormed' },
        UNNORMED.map(stat => renderCompanionChart(stat, state.activeSize, actions))
      )
    ])
  ])

const stageActions = (
  capture: ShallowRef<Capture | null>,
  dockHover: Ref<number | null>,
  pinnedSize: Ref<number | null>,
  selectAxis: (index: number) => void
): StageActions => {
  const togglePin = (index: number): void => {
    pinnedSize.value = pinnedSize.value === index ? null : index
  }
  return {
    onAxisChange: selectAxis,
    onHoverSize: index => (dockHover.value = index),
    onPointerLeave: () => (capture.value = null),
    onPointerMove: next => {
      selectAxis(next.axis)
      capture.value = next
    },
    onPress: next => {
      selectAxis(next.axis)
      if (next.ribbon !== null) togglePin(next.ribbon)
    },
    onTogglePin: togglePin
  }
}

/**
 * Integrated axis-pillar scaling widget for The Flock in Still Air: plots all
 * seven normed statistics across each flock size the sweep flew over their
 * norms on a shared logarithmic canvas with a spring column spotlight, magnetic
 * 2D ribbon proximity reticle, scroll-layer depth parallax, docked bar-gauge
 * readout for each size, and synchronized companion charts for group speed and
 * radio connectivity.
 */
export default defineComponent({
  name: 'ResultsScaling',
  setup() {
    const rootRef = ref<HTMLElement>()
    const hostRef = ref<HTMLElement>()
    const width = ref(688)
    const narrow = ref(false)
    const dockHover = ref<number | null>(null)
    const capture = shallowRef<Capture | null>(null)
    const pinnedSize = ref<number | null>(null)
    const activeAxis = ref(2)
    const fixedOn = ref(false)
    const springAxis = ref(2)
    const scrollOffset = ref(0)
    const panel = useId()
    const activeSize = computed(() => dockHover.value ?? capture.value?.ribbon ?? pinnedSize.value)
    const spring = createSpring({ held: still, position: springAxis, target: activeAxis })

    bindObservers(rootRef, hostRef, width, narrow, scrollOffset, spring)

    const selectAxis = (index: number): void => {
      if (activeAxis.value === index) return
      activeAxis.value = index
      spring.sync()
    }
    const actions = stageActions(capture, dockHover, pinnedSize, selectAxis)

    return () =>
      renderShell(
        rootRef,
        hostRef,
        fixedOn,
        pinnedSize,
        {
          activeAxis: activeAxis.value,
          activeSize: activeSize.value,
          capture: capture.value,
          fixedOn: fixedOn.value,
          narrow: narrow.value,
          panel,
          pinnedSize: pinnedSize.value,
          scrollOffset: scrollOffset.value,
          springAxis: springAxis.value,
          width: width.value
        },
        actions
      )
  }
})
