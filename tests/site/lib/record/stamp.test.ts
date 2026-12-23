import { readFileSync } from 'node:fs'
import { dirname, join, relative, resolve } from 'node:path'

import { parseAst, transformWithOxc } from 'vite'
import { describe, expect, it } from 'vitest'

import { repoRoot } from '../../../../docs/.vitepress/lib/paths.ts'

const root = repoRoot(import.meta.url)

/**
 * The paths from the repository's root that a module loads as it runs, meaning
 * its relative imports and re-exports once its types are stripped.
 */
async function imported(file: string): Promise<string[]> {
  const { code } = await transformWithOxc(readFileSync(join(root, file), 'utf8'), file)
  return parseAst(code).body.flatMap(node =>
    'source' in node && node.source && String(node.source.value).startsWith('.')
      ? [relative(root, resolve(root, dirname(file), String(node.source.value)))]
      : []
  )
}

/**
 * Every file the module at `file` loads, directly or through another, along
 * with itself.
 */
async function reached(file: string, seen: Set<string> = new Set()): Promise<Set<string>> {
  if (seen.has(file)) return seen
  seen.add(file)
  if (file.endsWith('.ts')) await Promise.all((await imported(file)).map(next => reached(next, seen)))
  return seen
}

describe('the flight stamp', () => {
  it('holds every file the roost view loads', async () => {
    const stamp = readFileSync(join(root, 'docs/pages/public/readme/flight.stamp'), 'utf8')
    const stamped = new Set(
      stamp
        .trim()
        .split('\n')
        .map(line => line.split('  ')[1])
    )
    const view = await reached('docs/.vitepress/theme/roost.ts')
    expect([...view].filter(file => !stamped.has(file))).toEqual([])
  })
})
