import { afterAll, describe, expect, it, vi } from 'vitest'
import type { VNode }                         from 'vue'

import theme from '../../theme/index.ts'

vi.mock('vitepress/theme-without-fonts', () => ({ default: { Layout: 'Layout' } }))
vi.mock('../../theme/credits/section.ts', () => ({ default: 'CreditsSection' }))
vi.mock('../../theme/credits/snapshots.ts', () => ({ default: 'CreditsSnapshots' }))
vi.mock('../../theme/crop.ts', () => ({ default: 'CropKept' }))
vi.mock('../../theme/identity/faces.ts', () => ({ default: 'IdentityFaces' }))
vi.mock('../../theme/identity/heat.ts', () => ({ default: 'IdentityHeat' }))
vi.mock('../../theme/identity/marks.ts', () => ({ default: 'IdentityMarks' }))
vi.mock('../../theme/identity/palette.ts', () => ({ default: 'IdentityPalette' }))
vi.mock('../../theme/kit/catalog.ts', () => ({ default: 'KitCatalog' }))
vi.mock('../../theme/lookout.ts', () => ({ default: 'LookoutFlight' }))
vi.mock('../../theme/front/hero.ts', () => ({ default: 'FrontHero' }))
vi.mock('../../theme/front/sky.ts', () => ({ default: 'FrontSky' }))
vi.mock('../../theme/not-found/page.ts', () => ({ default: 'NotFoundPage' }))
vi.mock('../../theme/pause.ts', () => ({ default: 'MotionPause' }))
vi.mock('../../theme/rules/neighbors.ts', () => ({ default: 'RulesNeighbors' }))
vi.mock('../../theme/rules/reach.ts', () => ({ default: 'RulesReach' }))
vi.mock('../../theme/rules/spacing.ts', () => ({ default: 'RulesSpacing' }))
vi.mock('../../theme/sources.ts', () => ({ default: 'SourcesFlock' }))
vi.mock('../../theme/threat.ts', () => ({ default: 'ThreatFront' }))

/**
 * Every module whose stand-in this file clears before the worker runs another.
 */
const MOCKED = [
  'vitepress/theme-without-fonts',
  '../../theme/credits/section.ts',
  '../../theme/credits/snapshots.ts',
  '../../theme/crop.ts',
  '../../theme/identity/faces.ts',
  '../../theme/identity/heat.ts',
  '../../theme/identity/marks.ts',
  '../../theme/identity/palette.ts',
  '../../theme/kit/catalog.ts',
  '../../theme/lookout.ts',
  '../../theme/front/hero.ts',
  '../../theme/front/sky.ts',
  '../../theme/not-found/page.ts',
  '../../theme/pause.ts',
  '../../theme/rules/neighbors.ts',
  '../../theme/rules/reach.ts',
  '../../theme/rules/spacing.ts',
  '../../theme/sources.ts',
  '../../theme/threat.ts'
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
      ['RulesNeighbors', 'RulesNeighbors'],
      ['RulesReach', 'RulesReach'],
      ['RulesSpacing', 'RulesSpacing'],
      ['ThreatFront', 'ThreatFront'],
      ['SourcesFlock', 'SourcesFlock']
    ])
  })

  it('fills the layout’s slots with the front page’s pieces, the pause, and the lost page', () => {
    const layout = theme.Layout() as VNode
    const slots  = layout.children as Record<string, () => VNode>
    expect(layout.type).toBe('Layout')
    expect(Object.fromEntries(Object.entries(slots).map(([name, slot]) => [name, slot().type]))).toEqual({
      'home-hero-before'      : 'FrontSky',
      'home-hero-info'        : 'FrontHero',
      'nav-bar-content-after' : 'MotionPause',
      'not-found'             : 'NotFoundPage'
    })
  })
})
