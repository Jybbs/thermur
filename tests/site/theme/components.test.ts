// @vitest-environment node
import { afterAll, describe, expect, it, vi } from 'vitest'
import { type Component, h, ref }             from 'vue'
import { renderToString }                     from 'vue/server-renderer'

import { PIECES } from '../../../docs/.vitepress/lib/kit/pieces.ts'

vi.resetModules()
vi.doMock('vitepress', () => ({
  useData  : () => ({ isDark: ref(false), page: ref({ relativePath: 'index.md' }) }),
  withBase : (path: string) => path
}))

const { COMPONENTS }            = await import('../../../docs/.vitepress/theme/components.ts')
const { default: FrontSky }     = await import('../../../docs/.vitepress/theme/front/sky.ts')
const { default: NotFoundPage } = await import('../../../docs/.vitepress/theme/not-found/page.ts')
const { default: MotionPause }  = await import('../../../docs/.vitepress/theme/pause.ts')

afterAll(() => {
  vi.doUnmock('vitepress')
  vi.resetModules()
})

/**
 * Renders `view` the way the site's build renders a page, in an environment
 * holding no browser global at all.
 */
const rendered = (view: Component): Promise<string> => renderToString(h(view))

describe('the widgets on the server', () => {
  it.each(Object.keys(COMPONENTS))('renders %s before any browser stands', async (name) => {
    expect(await rendered(COMPONENTS[name as keyof typeof COMPONENTS])).not.toBe('')
  })

  it('opens the kit’s catalog on its first piece', async () => {
    expect(await rendered(COMPONENTS.KitCatalog)).toContain(PIECES[0]!.name)
  })

  it.each([
    ['the page’s pause', MotionPause, 'motion-pause'],
    ['the front page’s sky', FrontSky, 'front-sky'],
    ['the missing page', NotFoundPage, 'not-found-stage']
  ] as const)('renders %s, which no page names as a widget, before any browser stands', async (_, view, held) => {
    expect(await rendered(view)).toContain(held)
  })
})
