import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { basename, dirname, join, relative, resolve } from 'node:path'

import { parseAst, transformWithOxc } from 'vite'
import { describe, expect, it } from 'vitest'

import { repoRoot } from '../../../../docs/.vitepress/lib/paths.ts'

const root = repoRoot(import.meta.url)

/**
 * The record the render writes of the identity, from the repository's root,
 * which names the mark the view traces its birds from.
 */
const IDENTITY = 'docs/.vitepress/lib/rendered/identity.json'

/**
 * The module listing what `@thermur/kit` exports, from the repository's root.
 */
const KIT = 'docs/kit/src/index.ts'

/**
 * The path from the repository's root that `source` names beside `file`.
 */
const beside = (file: string, source: unknown): string => relative(root, resolve(root, dirname(file), String(source)))

/**
 * The statements of a module once its types are stripped.
 */
async function statements(file: string): Promise<ReturnType<typeof parseAst>['body']> {
  const { code } = await transformWithOxc(readFileSync(join(root, file), 'utf8'), file)
  return parseAst(code).body
}

/**
 * The paths from the repository's root that a module loads as it runs, meaning
 * its relative imports and re-exports once its types are stripped, along with
 * the module behind each name it takes from `@thermur/kit`.
 */
async function imported(file: string): Promise<string[]> {
  const exported = new Map(
    (await statements(KIT)).flatMap(node =>
      node.type === 'ExportNamedDeclaration' && node.source
        ? node.specifiers.map(one => [said(one.exported), beside(KIT, node.source!.value)] as const)
        : []
    )
  )
  return (await statements(file)).flatMap(node => {
    if (node.type === 'ImportDeclaration' && node.source.value === '@thermur/kit') {
      return node.specifiers.map(one => (one.type === 'ImportSpecifier' ? exported.get(said(one.imported))! : KIT))
    }
    return 'source' in node && node.source && String(node.source.value).startsWith('.')
      ? [beside(file, node.source.value)]
      : []
  })
}

/**
 * The text of a name an import or export lists, written bare or quoted.
 */
const said = (name: { name: string } | { value: string }): string => ('name' in name ? name.name : name.value)

/**
 * Every file the module at `file` loads, directly or through another, along
 * with itself.
 */
async function reached(file: string, seen: Set<string> = new Set()): Promise<Set<string>> {
  if (seen.has(file)) return seen
  seen.add(file)
  if (/\.tsx?$/u.test(file)) await Promise.all((await imported(file)).map(next => reached(next, seen)))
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
    const sheets = [...view]
      .filter(file => file.endsWith('.tsx'))
      .map(file => `docs/kit/src/styles/${basename(file, '.tsx')}.css`)
    const loaded = [...view, ...sheets, 'docs/kit/src/styles/label.css', 'docs/.vitepress/theme/styles/roost.css']
    expect(sheets).not.toEqual([])
    expect(loaded.filter(file => !stamped.has(file))).toEqual([])
  })

  it('holds the mark the view traces its birds from', () => {
    const { marks } = JSON.parse(readFileSync(join(root, IDENTITY), 'utf8'))
    const stamp = readFileSync(join(root, 'docs/pages/public/readme/flight.stamp'), 'utf8')
    expect(stamp.split('\n').map(line => line.split('  ')[1])).toContain(`docs/pages/public/${marks.mark.dark}`)
  })

  it('holds the digest of each source as it stands', () => {
    const stamp = readFileSync(join(root, 'docs/pages/public/readme/flight.stamp'), 'utf8')
    const digest = (file: string): string =>
      createHash('sha256')
        .update(readFileSync(join(root, file)))
        .digest('hex')
    const lines = stamp.trim().split('\n')
    expect(lines).toEqual(lines.map(line => line.split('  ')[1]!).map(file => `${digest(file)}  ${file}`))
  })
})
