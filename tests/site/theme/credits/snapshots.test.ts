// @vitest-environment happy-dom
import { enableAutoUnmount, mount }        from '@vue/test-utils'
import { afterEach, describe, expect, it } from 'vitest'

import credit           from '../../../../docs/.vitepress/lib/rendered/credit.json' with { type: 'json' }
import CreditsSnapshots from '../../../../docs/.vitepress/theme/credits/snapshots.ts'
import section          from '../../../../docs/.vitepress/theme/styles/credits/section.css?raw'

enableAutoUnmount(afterEach)

describe('CreditsSnapshots', () => {
  it('draws a dot for each snapshot the record’s sample holds, evenly along one line', () => {
    const centers = mount(CreditsSnapshots).findAll('circle').map(dot => Number(dot.attributes('cx')))
    const steps   = centers.slice(1).map((center, index) => center - centers[index]!)
    expect(centers).toHaveLength(credit.snapshots)
    expect(new Set(steps).size).toBe(1)
  })

  it('warms every dot through the one gradient, from cool at the first time to hot at the last', () => {
    const band = mount(CreditsSnapshots)
    const ramp = band.get('linearGradient')
    expect(ramp.attributes()).toMatchObject({ gradientUnits: 'userSpaceOnUse', x1: '0' })
    expect(band.attributes('viewBox')!.split(' ')[2]).toBe(ramp.attributes('x2'))
    expect(ramp.findAll('stop').map(stop => stop.attributes('class')))
      .toEqual(['credits-cool', 'credits-mid', 'credits-hot'])
    expect(ramp.findAll('stop').map(stop => stop.attributes('offset'))).toEqual(['0', '0.5', '1'])
    expect(new Set(band.findAll('circle').map(dot => dot.attributes('fill'))))
      .toEqual(new Set([`url(#${ramp.attributes('id')!})`]))
  })

  it('runs its ramp from the coolest heat step each scheme shows to the hottest', () => {
    expect(section).toMatch(/--credits-cool\s*: light-dark\(var\(--th-heat-5\), var\(--th-heat-3\)\)/u)
    expect(section).toMatch(/--credits-hot\s*: light-dark\(var\(--th-heat-3\), var\(--th-heat-1\)\)/u)
  })

  it('hides from a screen reader, which reads the line’s own times', () => {
    expect(mount(CreditsSnapshots).attributes('aria-hidden')).toBe('true')
  })
})
