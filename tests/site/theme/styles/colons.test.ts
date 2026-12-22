import { describe, expect, it } from 'vitest'

import { lone } from '../../common/sheets.ts'

/**
 * The text of every sheet under the theme's styles and the kit's, by its path.
 */
const SHEETS = {
  ...import.meta.glob<string>('../../../../docs/.vitepress/theme/styles/**/*.css', {
    eager: true,
    import: 'default',
    query: '?raw'
  }),
  ...import.meta.glob<string>('../../../../docs/kit/src/styles/*.css', {
    eager: true,
    import: 'default',
    query: '?raw'
  })
}

/**
 * A declaration with one space on each side of its colon.
 */
const SPACED = /^[\w-]+ : \S/u

describe('a lone declaration', () => {
  it('is checked in every sheet the globs find', () => {
    expect(Object.keys(SHEETS).length).toBeGreaterThan(30)
  })

  it.for(Object.entries(SHEETS))('is spaced on both sides of its colon in %s', ([path, sheet]) => {
    const misspaced = lone(sheet).filter(({ text }) => !SPACED.test(text))
    expect(misspaced.map(({ line, text }) => `${path}:${line} ${text.split('\n')[0]}`)).toEqual([])
  })

  it('is found where a block holds nothing else, and a value’s own semicolon ends none', () => {
    const sheet =
      '/* a { b: c; } */\n.a { x: url(data:image/svg+xml;utf8,<svg/>); }\n.b {\n  y : 1;\n  z : 2;\n}\n@media (a) { .c { w: 3 } }\n'
    expect(lone(sheet)).toEqual([
      { line: 2, text: 'x: url(data:image/svg+xml;utf8,<svg/>)' },
      { line: 7, text: 'w: 3' }
    ])
  })

  it('is skipped in an empty block and found beside a nested rule', () => {
    expect(lone('.a {}\n.b { x: 1; .c { y: 2; z: 3 } }\n')).toEqual([{ line: 2, text: 'x: 1' }])
  })

  it('names the line its declaration opens on, below its block’s brace', () => {
    expect(lone('.a {\n  x : 1;\n}\n')).toEqual([{ line: 2, text: 'x : 1' }])
  })

  it('reads a character outside the Basic Multilingual Plane as part of its value', () => {
    expect(lone('.a { content : "😀"; }\n.b {\n  y : 1;\n}\n')).toEqual([
      { line: 1, text: 'content : "😀"' },
      { line: 3, text: 'y : 1' }
    ])
  })

  it('is misspaced where either side of its colon holds no space or more than one', () => {
    expect(['a: 1', 'a :1', 'a  : 1', 'a :  1', 'a : 1'].map(text => SPACED.test(text))).toEqual([
      false,
      false,
      false,
      false,
      true
    ])
  })
})
