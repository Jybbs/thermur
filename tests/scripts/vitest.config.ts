import { join } from 'node:path'

import { configDefaults, defineConfig } from 'vitest/config'

import { cacheDir, repoRoot } from '../../docs/.vitepress/lib/paths.ts'

const root = repoRoot(import.meta.url)

export default defineConfig({
  cacheDir: cacheDir(import.meta.url, 'vitest/scripts'),
  resolve: { alias: { '#scripts': join(root, '.github/scripts') } },
  root: import.meta.dirname,

  test: {
    expect: { requireAssertions: true },
    // The suite reads the label registry and the pull request template, which no test imports.
    forceRerunTriggers: [
      ...configDefaults.forceRerunTriggers,
      '**/*.lock',
      '**/.mise/**',
      '**/.github/labels.toml',
      '**/.github/PULL_REQUEST_TEMPLATE.md'
    ],
    fsModuleCachePath: cacheDir(import.meta.url, 'vitest/script-modules'),
    include: ['**/*.test.ts'],
    restoreMocks: true,
    sequence: { shuffle: true },
    testTimeout: 60_000,

    reporters:
      process.env.GITHUB_ACTIONS === undefined
        ? ['default']
        : ['default', ['github-actions', { jobSummary: { enabled: false } }]]
  }
})
