import { execFileSync } from 'node:child_process'
import path from 'node:path'

import { expect, it } from 'vitest'

import vitest from '../../../docs/.vitepress/config/vitest.config.ts'
import { repoRoot } from '../../../docs/.vitepress/lib/paths.ts'
import scripts from '../../scripts/vitest.config.ts'

const root = repoRoot(import.meta.url)

it('gives a case a minute before it fails', ({ task }) => {
  expect(task.timeout).toBe(60_000)
})

it('shares one environment across the suite’s test files', () => {
  expect(vitest.test?.isolate).toBe(false)
})

it('keeps the module cache in the current worktree', () => {
  expect(vitest.test?.fsModuleCachePath).toBe(path.join(root, '.cache/vitest/modules'))
})

it('runs every test file git tracks under tests/', () => {
  const tracked = execFileSync('git', ['ls-files', '--', 'tests/*.test.ts', 'tests/*.test.tsx'], {
    cwd: root,
    encoding: 'utf8'
  })
  const globs = [
    ...vitest.test!.include!.map(glob => path.join(root, 'docs', glob)),
    ...scripts.test!.include!.map(glob => path.join(scripts.root!, glob))
  ]
  const missed = tracked
    .split('\n')
    .filter(Boolean)
    .filter(file => !globs.some(glob => path.matchesGlob(path.join(root, file), glob)))

  expect(missed).toEqual([])
})
