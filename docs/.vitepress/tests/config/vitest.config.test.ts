import { expect, it } from 'vitest'

import vitest from '../../config/vitest.config.ts'

it('gives a case a minute before it fails', ({ task }) => {
  expect(task.timeout).toBe(60_000)
})

it('shares one environment across the suite’s test files', () => {
  expect(vitest.test?.isolate).toBe(false)
})
