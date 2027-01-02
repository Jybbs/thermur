import { join, matchesGlob } from 'node:path'

import { expect, it } from 'vitest'

import { ROOT } from './common/root.ts'
import scripts from './vitest.config.ts'

it.each([
  '.github/scripts/gh.ts',
  '.github/labels.toml',
  '.github/PULL_REQUEST_TEMPLATE.md',
  '.mise/config.toml',
  'pyproject.toml',
  'tests/scripts/fixtures/gh',
  'tests/scripts/package.json',
  'tests/scripts/vitest.config.ts',
  'uv.lock'
])('reruns the whole suite on a change to %s', file => {
  expect(scripts.test!.forceRerunTriggers!.some(trigger => matchesGlob(join(ROOT, file), trigger))).toBe(true)
})
