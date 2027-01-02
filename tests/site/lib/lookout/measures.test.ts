import { describe, expect, it } from 'vitest'

import { polarization } from '../../../../docs/.vitepress/lib/lookout/measures.ts'

describe('polarization', () => {
  it.for([
    { name: 'a flock flying as one', read: 1, velocities: [10, 0, 0, 3, 0, 0] },
    { name: 'headings that cancel', read: 0, velocities: [10, 0, 0, -4, 0, 0] },
    { name: 'headings at right angles', read: Math.SQRT1_2, velocities: [0, 9, 0, 0, 0, 2] }
  ])('reads $read for $name, whatever each speed', ({ read, velocities }) => {
    expect(polarization(velocities)).toBeCloseTo(read, 9)
  })
})
