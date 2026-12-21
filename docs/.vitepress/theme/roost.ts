import { Chip } from '@thermur/kit'
import { type Ref, type VNode, defineComponent, h, ref, watchEffect } from 'vue'

import type { CameraMode } from '../lib/roost/camera.ts'
import { MEASURES, ROOST, said } from '../lib/roost/flight.ts'
import type { Roost3DReading } from '../lib/roost/projection.ts'
import { useRoost3D } from '../lib/roost/stage.ts'

const ROOST_H = ROOST.height
const MAX_H = 300
const COL_TOP = 18
const COL_BOT = 282
const GRID_HEIGHTS = [0, 100, ROOST_H, 200, MAX_H] as const

const CAMS: readonly (readonly [CameraMode, string])[] = [
  ['orbit', 'Orbit'],
  ['follow', 'Follow ringed'],
  ['horizon', 'Horizon'],
  ['top', 'Overhead']
]

const yFor = (meters: number): number => COL_BOT - (Math.max(0, Math.min(MAX_H, meters)) / MAX_H) * (COL_BOT - COL_TOP)

function bellPath(hMean: number, hLow: number, hHigh: number): string {
  const sigma = Math.max(10, (hHigh - hLow) * 0.32)
  const pts: string[] = []
  for (let m = 0; m <= MAX_H; m += 6) {
    const d = (m - hMean) / sigma
    const w = Math.exp(-0.5 * d * d) * 74
    pts.push(`${(46 + w).toFixed(1)},${yFor(m).toFixed(1)}`)
  }
  return `M46,${yFor(0).toFixed(1)} L${pts.join(' L')} L46,${yFor(MAX_H).toFixed(1)} Z`
}

function altitudeGrid(): VNode[] {
  return GRID_HEIGHTS.map(m => {
    const y = yFor(m)
    const isRoost = m === ROOST_H
    return h('g', { key: m }, [
      h('line', {
        stroke: isRoost ? 'var(--th-series-2)' : 'var(--vp-c-divider)',
        'stroke-dasharray': isRoost ? '4 3' : undefined,
        'stroke-width': isRoost ? 1.4 : 1,
        x1: 46,
        x2: 192,
        y1: y.toFixed(1),
        y2: y.toFixed(1)
      }),
      h(
        'text',
        {
          fill: isRoost ? 'var(--th-series-2)' : 'var(--vp-c-text-2)',
          'font-family': 'var(--vp-font-family-mono)',
          'font-size': '9',
          'text-anchor': 'end',
          x: 40,
          y: (y + 3).toFixed(1)
        },
        `${m} m`
      )
    ])
  })
}

function altitudeMarkers(hMean: number, hLow: number, hHigh: number, hLed: number): VNode[] {
  const yMean = yFor(hMean)
  const yLow = yFor(hLow)
  const yHigh = yFor(hHigh)
  const yLed = yFor(hLed)
  const yRoost = yFor(ROOST_H)
  const yRoostLabel = Math.abs(yLed - (yRoost - 5)) < 12 ? yRoost + 11 : yRoost - 5
  return [
    h('line', { stroke: 'var(--vp-c-divider)', 'stroke-width': 1.2, x1: 46, x2: 46, y1: COL_TOP, y2: COL_BOT }),
    h('path', {
      d: bellPath(hMean, hLow, hHigh),
      fill: 'color-mix(in oklab, var(--th-lead) 28%, transparent)',
      stroke: 'var(--th-lead)',
      'stroke-width': 1.6
    }),
    h('line', {
      stroke: 'var(--vp-c-text-1)',
      'stroke-width': 2.4,
      x1: 46,
      x2: 46,
      y1: yHigh.toFixed(1),
      y2: yLow.toFixed(1)
    }),
    h('line', {
      stroke: 'var(--vp-c-text-1)',
      'stroke-width': 1.5,
      x1: 46,
      x2: 132,
      y1: yMean.toFixed(1),
      y2: yMean.toFixed(1)
    }),
    h('line', {
      stroke: 'var(--th-lead)',
      'stroke-dasharray': '2 2',
      'stroke-opacity': 0.55,
      'stroke-width': 1,
      x1: 46,
      x2: 134,
      y1: yLed.toFixed(1),
      y2: yLed.toFixed(1)
    }),
    h('circle', {
      cx: 136,
      cy: yLed.toFixed(1),
      fill: 'var(--th-lead)',
      r: 4.5,
      stroke: 'var(--vp-c-bg)',
      'stroke-width': 1.5
    }),
    h(
      'text',
      {
        fill: 'var(--th-lead)',
        'font-family': 'var(--vp-font-family-mono)',
        'font-size': '8.5',
        x: 144,
        y: (yLed + 3).toFixed(1)
      },
      'RINGED'
    ),
    h(
      'text',
      {
        fill: 'var(--th-series-2)',
        'font-family': 'var(--vp-font-family-mono)',
        'font-size': '8',
        'text-anchor': 'end',
        x: 192,
        y: yRoostLabel.toFixed(1)
      },
      'ROOST'
    )
  ]
}

function altitudeCard(reading: Roost3DReading): VNode {
  const hMean = reading.height
  const hLow = Math.max(0, Math.min(MAX_H, reading.low))
  const hHigh = Math.max(hLow + 4, Math.min(MAX_H, reading.high))
  const hLed = Math.max(0, Math.min(MAX_H, reading.ledHeight))
  return h('aside', { 'aria-label': 'Vertical altitude profile', class: 'roost-alt-card' }, [
    h('div', { class: 'roost-alt-head' }, [
      h('span', { class: 'roost-name' }, 'Altitude slice'),
      h('span', { class: 'roost-alt-val' }, `${Math.round(hMean)} m`)
    ]),
    h(
      'svg',
      { 'aria-hidden': 'true', class: 'roost-alt-svg', preserveAspectRatio: 'xMidYMid meet', viewBox: '0 0 200 300' },
      [
        h('rect', {
          fill: 'color-mix(in oklab, var(--th-series-2) 15%, transparent)',
          height: (yFor(ROOST_H - 30) - yFor(ROOST_H + 30)).toFixed(1),
          width: 146,
          x: 46,
          y: yFor(ROOST_H + 30).toFixed(1)
        }),
        ...altitudeGrid(),
        ...altitudeMarkers(hMean, hLow, hHigh, hLed)
      ]
    ),
    h('div', { class: 'roost-alt-foot' }, [
      h('span', `Low ${Math.round(hLow)} m`),
      h('span', `High ${Math.round(hHigh)} m`)
    ])
  ])
}

function telemetryRibbon(reading: Roost3DReading): VNode {
  const pol = reading.polarization ?? 0
  const spc = reading.spacing
  const hMean = reading.height
  const hLow = Math.max(0, Math.min(MAX_H, reading.low))
  const hHigh = Math.max(hLow + 4, Math.min(MAX_H, reading.high))
  return h('div', { class: 'roost-ribbon' }, [
    h('div', { class: 'roost-metric' }, [
      h('div', { class: 'roost-metric-top' }, [
        h('span', { class: 'roost-name' }, MEASURES[0].name),
        h('span', { class: 'roost-metric-num' }, said(MEASURES[0], reading))
      ]),
      h('div', { class: 'roost-gauge' }, [
        h('div', { class: 'roost-gauge-fill', style: { width: `${Math.round(pol * 100)}%` } }),
        h('div', { class: 'roost-gauge-tick', style: { left: '96%' }, title: 'Starling norm 0.96' })
      ]),
      h('p', { class: 'roost-metric-sub' }, 'Heading alignment on 0 to 1 · starling flocks hold 0.96.')
    ]),
    h('div', { class: 'roost-metric' }, [
      h('div', { class: 'roost-metric-top' }, [
        h('span', { class: 'roost-name' }, MEASURES[1].name),
        h('span', { class: 'roost-metric-num' }, said(MEASURES[1], reading))
      ]),
      h('div', { class: 'roost-gauge' }, [
        h('div', { class: 'roost-gauge-band', style: { left: '37.5%', width: '56.25%' } }),
        h('div', { class: 'roost-gauge-fill', style: { width: `${Math.min(100, Math.round((spc / 32) * 100))}%` } }),
        h('div', { class: 'roost-gauge-tick', style: { left: `${((ROOST.spacing / 32) * 100).toFixed(1)}%` } })
      ]),
      h('p', { class: 'roost-metric-sub' }, `Launched ${ROOST.spacing} m apart · shaded outdoor drone band 12–30 m.`)
    ]),
    h('div', { class: 'roost-metric' }, [
      h('div', { class: 'roost-metric-top' }, [
        h('span', { class: 'roost-name' }, MEASURES[2].name),
        h('span', { class: 'roost-metric-num' }, said(MEASURES[2], reading))
      ]),
      h('div', { class: 'roost-gauge' }, [
        h('div', {
          class: 'roost-gauge-band',
          style: {
            left: `${((hLow / MAX_H) * 100).toFixed(1)}%`,
            width: `${Math.max(2, ((hHigh - hLow) / MAX_H) * 100).toFixed(1)}%`
          }
        }),
        h('div', {
          class: 'roost-gauge-fill',
          style: { width: `${Math.min(100, Math.round((hMean / MAX_H) * 100))}%` }
        }),
        h('div', { class: 'roost-gauge-tick', style: { left: '50%' } })
      ]),
      h('p', { class: 'roost-metric-sub' }, `Mean flock elevation against the ${ROOST_H} m roost ceiling.`)
    ])
  ])
}

interface StageProps {
  clockSlot: Ref<HTMLElement | undefined>
  host: Ref<HTMLElement | undefined>
  ledSlot: Ref<HTMLElement | undefined>
  mode: CameraMode
  onDown: (event: PointerEvent) => void
  onMove: (event: PointerEvent) => void
  pickCam: (next: CameraMode) => void
}

function stageCard({ clockSlot, host, ledSlot, mode, onDown, onMove, pickCam }: StageProps): VNode {
  return h('div', { class: 'roost-stage-card', onPointerdown: onDown, onPointermove: onMove }, [
    h('div', {
      'aria-label': 'Interactive 3D view of the murmuration over its circular roost',
      class: 'roost-stage',
      ref: host,
      role: 'img'
    }),
    h('div', { class: 'roost-hud-top' }, [
      h('div', { class: 'roost-chips' }, [
        h(Chip, { name: 'Time', shape: '000 s', value: clockSlot }),
        h(Chip, { name: 'Ringed', shape: '000 m', value: ledSlot })
      ]),
      h('span', { class: 'roost-drag-hint' }, 'Drag to orbit')
    ]),
    h('div', { class: 'roost-hud-bottom' }, [
      h(
        'div',
        { 'aria-label': 'Camera presets', class: 'roost-cams', role: 'radiogroup' },
        CAMS.map(([key, label]) =>
          h(
            'button',
            {
              'aria-checked': String(mode === key),
              class: 'roost-cam',
              key: key,
              onClick: () => pickCam(key),
              role: 'radio',
              type: 'button'
            },
            label
          )
        )
      )
    ])
  ])
}

/**
 * 3D roost flight deck paired with a live vertical altitude-distribution
 * column and a three-metric reference telemetry ribbon. Drag to orbit the 3D
 * flock over the gridded circular roost disk with its 150 m altitude ring,
 * drop shadows, and fading trails, or switch camera presets (`Orbit` rotates
 * continuously; `Follow ringed`, `Horizon`, and `Overhead` hold steady).
 */
export default defineComponent({
  name: 'RoostView',
  setup() {
    const mode = ref<CameraMode>('orbit')
    const { drag, host, reading, setMode } = useRoost3D()
    const clockSlot = ref<HTMLElement>()
    const ledSlot = ref<HTMLElement>()
    let lastX = 0
    let lastY = 0
    watchEffect(() => {
      if (clockSlot.value) clockSlot.value.textContent = `${Math.floor(reading.value.seconds)} s`
      if (ledSlot.value) ledSlot.value.textContent = `${Math.round(reading.value.ledHeight)} m`
    })
    const pickCam = (next: CameraMode): void => {
      mode.value = next
      setMode(next)
    }
    const onDown = (event: PointerEvent): void => {
      if ((event.target as HTMLElement | null)?.closest('.roost-cams')) return
      ;(event.currentTarget as HTMLElement).setPointerCapture(event.pointerId)
      lastX = event.clientX
      lastY = event.clientY
    }
    const onMove = (event: PointerEvent): void => {
      const element = event.currentTarget as HTMLElement
      if (!element.hasPointerCapture(event.pointerId)) return
      drag((event.clientX - lastX) * -0.008, (event.clientY - lastY) * 0.006)
      lastX = event.clientX
      lastY = event.clientY
    }
    return () =>
      h('figure', { class: 'roost' }, [
        h('section', { 'aria-label': '3D roost flight deck with vertical altitude column', class: 'roost-deck' }, [
          h('div', { class: 'roost-main' }, [
            stageCard({ clockSlot, host, ledSlot, mode: mode.value, onDown, onMove, pickCam }),
            altitudeCard(reading.value)
          ]),
          telemetryRibbon(reading.value)
        ])
      ])
  }
})
