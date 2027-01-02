import { execFileSync } from 'node:child_process'
import path from 'node:path'

import { expect, it } from 'vitest'

import site from '../../docs/.vitepress/tsconfig.json?raw'
import scripts from '../scripts/tsconfig.json?raw'
import { repoRoot } from '../../docs/.vitepress/lib/paths.ts'

const root = repoRoot(import.meta.url)

it('type-checks every TypeScript file git tracks under tests/', () => {
  const tracked = execFileSync('git', ['ls-files', '--', 'tests/*.ts', 'tests/*.tsx'], { cwd: root, encoding: 'utf8' })
  const globs = [
    { folder: 'docs/.vitepress', tsconfig: site },
    { folder: 'tests/scripts', tsconfig: scripts }
  ].flatMap(({ folder, tsconfig }) =>
    // An entry naming a folder reaches every file below it, as `tsc` reads a folder in `include`.
    (JSON.parse(tsconfig) as { include: string[] }).include
      .flatMap(entry => [entry, `${entry}/**`])
      .map(glob => path.join(root, folder, glob))
  )
  const missed = tracked
    .split('\n')
    .filter(Boolean)
    .filter(file => !globs.some(glob => path.matchesGlob(path.join(root, file), glob)))

  expect(missed).toEqual([])
})
