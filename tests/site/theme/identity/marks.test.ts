// @vitest-environment happy-dom
import { mount }                              from '@vue/test-utils'
import { afterAll, describe, expect, it, vi } from 'vitest'

import { shadeOf } from '../../../../docs/.vitepress/lib/identity.ts'
import source      from '../../../../docs/.vitepress/lib/rendered/identity.json' with { type: 'json' }

vi.resetModules()
vi.doMock('vitepress', () => ({ withBase: (path: string) => `/base${path}` }))

const { default: IdentityMarks } = await import('../../../../docs/.vitepress/theme/identity/marks.ts')

afterAll(() => {
  vi.doUnmock('vitepress')
  vi.resetModules()
})

describe('IdentityMarks', () => {
  it('draws a card per mark, each file on the ground of its scheme, saved on a press', () => {
    const sides = mount(IdentityMarks).findAll('.identity-side')
    const files = Object.values(source.marks).flatMap(pair => [pair.light, pair.dark])
    expect(sides.map(side => side.attributes('download'))).toEqual(files)
    expect(sides.map(side => side.attributes('href'))).toEqual(files.map(file => `/base/${file}`))
    expect((sides[1]!.element as HTMLElement).style.backgroundColor).toBe(shadeOf('ground', 'dark'))
    expect(sides.map(side => (side.element as HTMLElement).style.color))
      .toEqual(Object.values(source.marks).flatMap(() => [shadeOf('ink', 'light'), shadeOf('ink', 'dark')]))
  })

  it('sets dusk across every card from its slider, opening at the middle', async () => {
    const widget = mount(IdentityMarks, { attachTo: document.body })
    const figure = widget.get('figure').element as HTMLElement
    const thumb  = widget.get<HTMLElement>('[role=slider]')
    expect(figure.style.getPropertyValue('--th-dusk')).toBe('50%')
    thumb.element.focus()
    await thumb.trigger('keydown', { key: 'Home' })
    expect(figure.style.getPropertyValue('--th-dusk')).toBe('0%')
  })
})
