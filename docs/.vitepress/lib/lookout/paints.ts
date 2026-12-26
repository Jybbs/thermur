import { type Tones, translucent } from '../canvas/tones.ts'
import * as common from '../common.ts'
import { type Scheme, colorOf, shadeOf } from '../identity.ts'

/**
 * The gradients and colors the flame fills with in one scheme, each gradient
 * spanning a unit that a transform stretches to the shape it fills.
 */
export interface Paints {
  bed: CanvasGradient
  contour: string
  glow: CanvasGradient
  licks: CanvasGradient
  puff: CanvasGradient
  sparks: readonly string[]
  tongues: readonly CanvasGradient[]
}

type Stops = readonly (readonly [number, string, number])[]

const stopped = (gradient: CanvasGradient, stops: Stops): CanvasGradient => {
  for (const [at, hex, alpha] of stops) gradient.addColorStop(at, translucent(hex, alpha))
  return gradient
}

/**
 * A gradient from a shape's foot at zero to its tip one unit above.
 */
const rising = (ctx: CanvasRenderingContext2D, stops: Stops): CanvasGradient =>
  stopped(ctx.createLinearGradient(0, 0, 0, -1), stops)

/**
 * A gradient from the middle of a unit circle to its rim.
 */
const round = (ctx: CanvasRenderingContext2D, stops: Stops): CanvasGradient =>
  stopped(ctx.createRadialGradient(0, 0, 0, 0, 0, 1), stops)

/**
 * The tongues' gradients, the outer sheath first and the core last.
 */
const layered = (ctx: CanvasRenderingContext2D, dark: boolean, tones: Tones): CanvasGradient[] => {
  const [kindle, ember, autumn, pompeian, flame] = tones.heat as [string, string, string, string, string]
  const eureka = colorOf('eureka')
  const core = common.mix(eureka, shadeOf('ink', 'dark'), 0.6)
  const [sheath, hem] = dark ? [pompeian, autumn] : [flame, pompeian]
  const [body, waist] = dark ? [ember, kindle] : [autumn, ember]
  return [
    rising(ctx, [
      [0, sheath, 0.66],
      [0.46, hem, 0.55],
      [0.83, ember, 0.29],
      [1, flame, 0]
    ]),
    rising(ctx, [
      [0, body, 0.76],
      [0.42, waist, 0.67],
      [0.79, ember, 0.34],
      [1, autumn, 0]
    ]),
    rising(ctx, [
      [0, core, 0.92],
      [0.37, eureka, 0.83],
      [0.77, kindle, 0.43],
      [1, ember, 0]
    ])
  ]
}

/**
 * Builds the flame's paints in `scheme` from the identity's heat ramp, its
 * warning yellow, and its ink and ground.
 */
export function paintsOf(ctx: CanvasRenderingContext2D, scheme: Scheme, tones: Tones): Paints {
  const [kindle, ember, autumn, pompeian, flame] = tones.heat as [string, string, string, string, string]
  const eureka = colorOf('eureka')
  const dark = scheme === 'dark'
  const smoke = common.mix(shadeOf('ink', scheme), shadeOf('ground', scheme), 0.55)
  return {
    bed: round(ctx, [
      [0, eureka, 1],
      [0.55, autumn, 0.9],
      [1, flame, 0.15]
    ]),
    contour: dark ? kindle : shadeOf('lead', 'light'),
    glow: round(ctx, [
      [0, ember, dark ? 0.3 : 0.2],
      [0.5, autumn, dark ? 0.12 : 0.09],
      [1, autumn, 0]
    ]),
    licks: rising(ctx, [
      [0, ember, 0],
      [0.35, ember, 0.45],
      [0.7, kindle, 0.3],
      [1, eureka, 0]
    ]),
    puff: round(ctx, [
      [0, smoke, 1],
      [1, smoke, 0]
    ]),
    sparks: [kindle, ember, autumn, dark ? eureka : pompeian],
    tongues: layered(ctx, dark, tones)
  }
}
