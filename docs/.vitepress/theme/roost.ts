import { Chip } from '@thermur/kit'
import { type Ref, type VNode, defineComponent, h, ref, watchEffect } from 'vue'

import type { CameraMode } from '../lib/roost/camera.ts'
import { CEILING as MAX_H, MEASURES, ROOST, said } from '../lib/roost/flight.ts'
import type { Roost3DReading } from '../lib/roost/projection.ts'
import { useRoost3D } from '../lib/roost/stage.ts'

const ROOST_H = ROOST.height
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

function profilePath(bins: number[]): string {
  const peak = Math.max(1, ...bins)
  return bins
    .map((count, band) => {
      const width = ((74 * count) / peak).toFixed(1)
      return `M46,${yFor(10 * band)}h${width}V${yFor(10 * (band + 1))}H46Z`
    })
    .join('')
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

function altitudeMarkers({ bins, height, high, low, ledHeight }: Roost3DReading): VNode[] {
  const yLed = yFor(ledHeight)
  const yRoost = yFor(ROOST_H)
  const yMean = yFor(height)
  const ink = 'var(--vp-c-text-1)'
  const lead = 'var(--th-lead)'
  const type = { 'font-family': 'var(--vp-font-family-mono)', 'font-size': 8.5 }
  return [
    h('line', { stroke: 'var(--vp-c-divider)', x1: 46, x2: 46, y1: COL_TOP, y2: COL_BOT }),
    h('path', { d: profilePath(bins), fill: lead, opacity: 0.55 }),
    h('line', { stroke: ink, 'stroke-width': 2.4, x1: 46, x2: 46, y1: yFor(high), y2: yFor(low) }),
    h('line', { stroke: ink, 'stroke-width': 1.5, x1: 46, x2: 132, y1: yMean, y2: yMean }),
    h('line', { stroke: lead, 'stroke-dasharray': '2 2', x1: 46, x2: 134, y1: yLed, y2: yLed }),
    h('circle', { cx: 136, cy: yLed, fill: lead, r: 4.5, stroke: 'var(--vp-c-bg)', 'stroke-width': 1.5 }),
    h('text', { ...type, fill: lead, x: 144, y: yLed + 3 }, 'RINGED'),
    h(
      'text',
      { ...type, fill: 'var(--th-series-2)', x: 144, y: Math.abs(yLed - yRoost + 5) < 12 ? yRoost + 11 : yRoost - 5 },
      'ROOST'
    )
  ]
}

function altitudeCard(reading: Roost3DReading): VNode {
  const hMean = reading.height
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
        ...altitudeMarkers(reading)
      ]
    ),
    h('div', { class: 'roost-alt-foot' }, [
      h('span', `Low ${Math.round(reading.low)} m`),
      h('span', `High ${Math.round(reading.high)} m`)
    ])
  ])
}

const percent = (share: number): string => `${Math.min(100, Math.max(0, share * 100))}%`

function telemetryRibbon(reading: Roost3DReading): VNode {
  const metric = (
    index: 0 | 1 | 2,
    fraction: number,
    tick: number,
    caption: string,
    band?: [number, number]
  ): VNode => {
    const measure = MEASURES[index]
    return h('div', { class: 'roost-metric' }, [
      h('div', { class: 'roost-metric-top' }, [
        h('span', { class: 'roost-name' }, measure.name),
        h('span', { class: 'roost-metric-num' }, said(measure, reading))
      ]),
      h('div', { class: 'roost-gauge' }, [
        band &&
          h('div', { class: 'roost-gauge-band', style: { left: percent(band[0]), width: percent(band[1] - band[0]) } }),
        h('div', { class: 'roost-gauge-fill', style: { width: percent(fraction) } }),
        h('div', { class: 'roost-gauge-tick', style: { left: percent(tick) } })
      ]),
      h('p', { class: 'roost-metric-sub' }, caption)
    ])
  }
  return h('div', { class: 'roost-ribbon' }, [
    metric(
      0,
      reading.polarization ?? 0,
      0.96,
      'At 1, all drones fly in the same direction. The starling average was 0.96.'
    ),
    metric(1, reading.spacing / 32, ROOST.spacing / 32, 'Mean distance to the nearest drone. The band marks 12–30 m.', [
      12 / 32,
      30 / 32
    ]),
    metric(
      2,
      reading.height / MAX_H,
      ROOST_H / MAX_H,
      `Mean height above ground. The line marks the ${ROOST_H} m guide. ` +
        'The band runs from the lowest drone to the highest.',
      [reading.low / MAX_H, reading.high / MAX_H]
    )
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
        h('section', { 'aria-label': 'Flock over the roost and altitude profile', class: 'roost-deck' }, [
          h('div', { class: 'roost-main' }, [
            stageCard({ clockSlot, host, ledSlot, mode: mode.value, onDown, onMove, pickCam }),
            altitudeCard(reading.value)
          ]),
          telemetryRibbon(reading.value)
        ])
      ])
  }
})
