import { afterAll, describe, expect, it, vi } from 'vitest'
import type { VNode } from 'vue'

import theme from '../../../docs/.vitepress/theme/index.ts'

vi.hoisted(() => {
  vi.resetModules()
})

vi.mock('vitepress/theme-without-fonts', () => ({ default: { Layout: 'Layout' } }))
vi.mock('../../../docs/.vitepress/theme/credits/section.ts', () => ({ default: 'CreditsSection' }))
vi.mock('../../../docs/.vitepress/theme/credits/snapshots.ts', () => ({ default: 'CreditsSnapshots' }))
vi.mock('../../../docs/.vitepress/theme/crop.ts', () => ({ default: 'CropKept' }))
vi.mock('../../../docs/.vitepress/theme/identity/faces.ts', () => ({ default: 'IdentityFaces' }))
vi.mock('../../../docs/.vitepress/theme/identity/heat.ts', () => ({ default: 'IdentityHeat' }))
vi.mock('../../../docs/.vitepress/theme/identity/marks.ts', () => ({ default: 'IdentityMarks' }))
vi.mock('../../../docs/.vitepress/theme/identity/palette.ts', () => ({ default: 'IdentityPalette' }))
vi.mock('../../../docs/.vitepress/theme/kit/catalog.ts', () => ({ default: 'KitCatalog' }))
vi.mock('../../../docs/.vitepress/theme/lookout.ts', () => ({ default: 'LookoutFlight' }))
vi.mock('../../../docs/.vitepress/theme/roost.ts', () => ({ default: 'RoostView' }))
vi.mock('../../../docs/.vitepress/theme/front/hero.ts', () => ({ default: 'FrontHero' }))
vi.mock('../../../docs/.vitepress/theme/front/sky.ts', () => ({ default: 'FrontSky' }))
vi.mock('../../../docs/.vitepress/theme/not-found/page.ts', () => ({ default: 'NotFoundPage' }))
vi.mock('../../../docs/.vitepress/theme/pause.ts', () => ({ default: 'MotionPause' }))
vi.mock('../../../docs/.vitepress/theme/rules/neighbors.ts', () => ({ default: 'RulesNeighbors' }))
vi.mock('../../../docs/.vitepress/theme/rules/reach.ts', () => ({ default: 'RulesReach' }))
vi.mock('../../../docs/.vitepress/theme/rules/spacing.ts', () => ({ default: 'RulesSpacing' }))
vi.mock('../../../docs/.vitepress/theme/sources.ts', () => ({ default: 'SourcesFlock' }))
vi.mock('../../../docs/.vitepress/theme/still-air.ts', () => ({ default: 'ResultsScaling' }))
vi.mock('../../../docs/.vitepress/theme/threat.ts', () => ({ default: 'ThreatFront' }))

/**
 * Every module whose stand-in this file clears before the worker runs another.
 */
const MOCKED = [
  'vitepress/theme-without-fonts',
  '../../../docs/.vitepress/theme/credits/section.ts',
  '../../../docs/.vitepress/theme/credits/snapshots.ts',
  '../../../docs/.vitepress/theme/crop.ts',
  '../../../docs/.vitepress/theme/identity/faces.ts',
  '../../../docs/.vitepress/theme/identity/heat.ts',
  '../../../docs/.vitepress/theme/identity/marks.ts',
  '../../../docs/.vitepress/theme/identity/palette.ts',
  '../../../docs/.vitepress/theme/kit/catalog.ts',
  '../../../docs/.vitepress/theme/lookout.ts',
  '../../../docs/.vitepress/theme/roost.ts',
  '../../../docs/.vitepress/theme/front/hero.ts',
  '../../../docs/.vitepress/theme/front/sky.ts',
  '../../../docs/.vitepress/theme/not-found/page.ts',
  '../../../docs/.vitepress/theme/pause.ts',
  '../../../docs/.vitepress/theme/rules/neighbors.ts',
  '../../../docs/.vitepress/theme/rules/reach.ts',
  '../../../docs/.vitepress/theme/rules/spacing.ts',
  '../../../docs/.vitepress/theme/sources.ts',
  '../../../docs/.vitepress/theme/still-air.ts',
  '../../../docs/.vitepress/theme/threat.ts'
] as const

afterAll(() => {
  for (const specifier of MOCKED) {
    vi.doUnmock(specifier)
  }
  vi.resetModules()
})

describe('the theme', () => {
  it('extends the default theme without its faces', () => {
    expect(theme.extends).toEqual({ Layout: 'Layout' })
  })

  it('registers the widgets a page’s rules and its footnotes write by name', () => {
    const component = vi.fn<(name: string, widget: unknown) => void>()
    theme.enhanceApp({ app: { component } } as unknown as Parameters<typeof theme.enhanceApp>[0])
    expect(component.mock.calls).toEqual([
      ['CreditsSection', 'CreditsSection'],
      ['CreditsSnapshots', 'CreditsSnapshots'],
      ['CropKept', 'CropKept'],
      ['IdentityFaces', 'IdentityFaces'],
      ['IdentityHeat', 'IdentityHeat'],
      ['IdentityMarks', 'IdentityMarks'],
      ['IdentityPalette', 'IdentityPalette'],
      ['KitCatalog', 'KitCatalog'],
      ['LookoutFlight', 'LookoutFlight'],
      ['RoostView', 'RoostView'],
      ['ResultsScaling', 'ResultsScaling'],
      ['RulesNeighbors', 'RulesNeighbors'],
      ['RulesReach', 'RulesReach'],
      ['RulesSpacing', 'RulesSpacing'],
      ['ThreatFront', 'ThreatFront'],
      ['SourcesFlock', 'SourcesFlock']
    ])
  })

  it('fills the layout’s slots with the front page’s pieces, the pause, and the lost page', () => {
    const layout = theme.Layout() as VNode
    const slots = layout.children as Record<string, () => VNode>
    expect(layout.type).toBe('Layout')
    expect(Object.fromEntries(Object.entries(slots).map(([name, slot]) => [name, slot().type]))).toEqual({
      'home-hero-before': 'FrontSky',
      'home-hero-info': 'FrontHero',
      'nav-bar-content-after': 'MotionPause',
      'not-found': 'NotFoundPage'
    })
  })
})
