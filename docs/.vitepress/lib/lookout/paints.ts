import { type Tones, translucent } from '../canvas/tones.ts'
import { type Scheme, colorOf, shadeOf } from '../identity.ts'

/**
 * The gradients and colors the flame and its hearth fill with in one scheme,
 * each gradient spanning a unit that a transform stretches to the shape it
 * fills. The coals' gradient runs across a unit circle from its west rim to
 * its east one, and the spark colors run in the order the motes take them,
 * every fourth one the scheme's brightest.
 */
export interface Paints {
  ash: string
  coals: CanvasGradient
  collar: string
  contour: string
  glow: CanvasGradient
  lead: string
  licks: CanvasGradient
  puff: CanvasGradient
  sparks: readonly string[]
  tongues: readonly CanvasGradient[]
}

type Stops = readonly (readonly [number, string, number])[]

/**
 * The most a tongue's burn lifts its opacity by, which every stop of a
 * tongue's gradient is written at so the canvas's own opacity can lower it.
 */
export const LIFT = 1.08

/**
 * The tones the flame draws in that the palette names no color for, each in
 * the dark scheme and the light: the cold ash on a hearth with no fire set,
 * the brightest of the coals, the foot of the flame's core, and its smoke.
 * The light scheme's core takes `waist` where the dark one takes the
 * palette's warning yellow.
 */
const SHADE = {
  ash: { dark: '#a6a5a4', light: '#5b5b5e' },
  coal: { dark: '#f4d36a', light: '#e8a62c' },
  core: { dark: '#fff2c6', light: '#fdf0b8' },
  smoke: { dark: '#655957', light: '#7a6c67' },
  waist: '#e8b234'
} as const

/**
 * Fills an ellipse `rx` by `ry` about `x` and `y`, a circle unless `ry` is
 * given, with a unit `gradient`.
 */
export function blot(
  ctx: CanvasRenderingContext2D,
  gradient: CanvasGradient,
  x: number,
  y: number,
  rx: number,
  ry = rx
): void {
  ctx.save()
  ctx.translate(x, y)
  ctx.scale(rx, ry)
  ctx.fillStyle = gradient
  ctx.beginPath()
  ctx.arc(0, 0, 1, 0, Math.PI * 2)
  ctx.fill()
  ctx.restore()
}

const stopped = (gradient: CanvasGradient, stops: Stops, lift = 1): CanvasGradient => {
  for (const [at, hex, alpha] of stops) gradient.addColorStop(at, translucent(hex, alpha * lift))
  return gradient
}

/**
 * A gradient from a shape's foot at zero to its tip one unit above, every
 * stop's opacity `lift` times what it names.
 */
const rising = (ctx: CanvasRenderingContext2D, stops: Stops, lift = 1): CanvasGradient =>
  stopped(ctx.createLinearGradient(0, 0, 0, -1), stops, lift)

/**
 * A gradient from the middle of a unit circle to its rim.
 */
const round = (ctx: CanvasRenderingContext2D, stops: Stops): CanvasGradient =>
  stopped(ctx.createRadialGradient(0, 0, 0, 0, 0, 1), stops)

/**
 * The tongues' gradients, the outer sheath first and the core last.
 */
const layered = (ctx: CanvasRenderingContext2D, scheme: Scheme, tones: Tones): CanvasGradient[] => {
  const [kindle, ember, autumn, pompeian, flame] = tones.heat as [string, string, string, string, string]
  const eureka = colorOf('eureka')
  const layers: Record<Scheme, Stops[]> = {
    dark: [
      [
        [0, pompeian, 0.64],
        [0.45, autumn, 0.54],
        [0.82, ember, 0.28],
        [1, flame, 0]
      ],
      [
        [0, ember, 0.76],
        [0.42, kindle, 0.68],
        [0.78, ember, 0.34],
        [1, autumn, 0]
      ],
      [
        [0, SHADE.core.dark, 0.9],
        [0.36, eureka, 0.82],
        [0.76, kindle, 0.42],
        [1, ember, 0]
      ]
    ],
    light: [
      [
        [0, flame, 0.68],
        [0.48, pompeian, 0.56],
        [0.84, autumn, 0.3],
        [1, pompeian, 0]
      ],
      [
        [0, autumn, 0.76],
        [0.42, ember, 0.66],
        [0.8, kindle, 0.34],
        [1, autumn, 0]
      ],
      [
        [0, SHADE.core.light, 0.92],
        [0.38, SHADE.waist, 0.84],
        [0.78, ember, 0.44],
        [1, autumn, 0]
      ]
    ]
  }
  return layers[scheme].map(stops => rising(ctx, stops, LIFT))
}

/**
 * The gradients of the hearth in `scheme`: its coals from rim to rim, and the
 * glow over them.
 */
const hearthOf = (ctx: CanvasRenderingContext2D, scheme: Scheme, tones: Tones): Pick<Paints, 'coals' | 'glow'> => {
  const [, ember, autumn, , flame] = tones.heat as [string, string, string, string, string]
  const dark = scheme === 'dark'
  return {
    coals: stopped(ctx.createLinearGradient(-1, 0, 1, 0), [
      [0, flame, 0.2],
      [0.22, autumn, 1],
      [0.5, SHADE.coal[scheme], 1],
      [0.78, autumn, 1],
      [1, flame, 0.2]
    ]),
    glow: round(ctx, [
      [0, dark ? colorOf('eureka') : ember, dark ? 0.42 : 0.28],
      [0.45, ember, dark ? 0.2 : 0.14],
      [1, autumn, 0]
    ])
  }
}

/**
 * Builds the flame's paints in `scheme` from the identity's heat ramp, its
 * warning yellow, its ink, and its lead.
 */
export function paintsOf(ctx: CanvasRenderingContext2D, scheme: Scheme, tones: Tones): Paints {
  const [kindle, ember, autumn] = tones.heat as [string, string, string]
  const eureka = colorOf('eureka')
  const dark = scheme === 'dark'
  const [lick, tip] = dark ? [ember, kindle] : [autumn, ember]
  return {
    ...hearthOf(ctx, scheme, tones),
    ash: translucent(SHADE.ash[scheme], dark ? 0.25 : 0.28),
    collar: tones.ink(scheme, 0.45),
    contour: dark ? kindle : shadeOf('lead', 'light'),
    lead: shadeOf('lead', scheme),
    licks: rising(ctx, [
      [0, lick, 0],
      [0.35, lick, 1],
      [0.7, tip, 0.65],
      [1, dark ? eureka : ember, 0]
    ]),
    puff: round(ctx, [
      [0, SHADE.smoke[scheme], 1],
      [1, SHADE.smoke[scheme], 0]
    ]),
    sparks: Array.from({ length: 12 }, (_, i) => (i % 4 ? tones.heat[i % 3]! : dark ? eureka : autumn)),
    tongues: layered(ctx, scheme, tones)
  }
}
