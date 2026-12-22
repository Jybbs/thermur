import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

import { type MarkdownRenderer, createMarkdownRenderer, disposeMdItInstance } from 'vitepress'

import { docsDir, repoRoot } from './paths.ts'

type Tokens = ReturnType<MarkdownRenderer['parse']>

/**
 * Each character GitHub drops from a heading's text as it writes the heading's
 * fragment, meaning every character but a space, a hyphen, and those of the
 * Unicode word class at https://www.unicode.org/reports/tr18/#word, which keeps
 * a variation selector such as U+FE0F and a zero-width joiner.
 */
const DROPPED = /[^\p{Alphabetic}\p{M}\p{Nd}\p{Pc}\p{Join_Control} -]/gu

/**
 * The name a raw `<a>` anchor gives its place in the page, which GitHub keeps
 * as a fragment beside the headings' own.
 */
const RAW_ANCHOR = /<a\s[^>]*?\b(?:id|name)="([^"]+)"/gu

/**
 * The address a raw `<a>` anchor links.
 */
const RAW_LINK = /<a\s[^>]*?\bhref="([^"]+)"/gu

/**
 * Lists every fragment GitHub writes in the Markdown file `tokens` parses, each
 * heading's and each raw anchor's.
 */
function fragmentsOf(tokens: Tokens): Set<string> {
  return new Set(
    tokens
      .flatMap(token => [token, ...(token.children ?? [])])
      .flatMap(token => (token.type === 'heading_open' ? [token.attrGet('id') ?? ''] : matched(token, RAW_ANCHOR)))
  )
}

/**
 * Lists the first group of each match `pattern` finds in a raw HTML token,
 * and nothing for any other token.
 */
function matched(token: Tokens[number], pattern: RegExp): string[] {
  return token.type.startsWith('html') ? [...token.content.matchAll(pattern)].flatMap(([, group]) => group ?? []) : []
}

/**
 * Writes a heading's text as the fragment GitHub writes for it, lowercased,
 * each space a hyphen, and every other character outside the word class
 * dropped, per https://docs.github.com/en/get-started/writing-on-github/getting-started-with-writing-and-formatting-on-github/basic-writing-and-formatting-syntax#section-links,
 * where the anchor plugin appends `-1`, `-2`, and on to a fragment an earlier
 * heading already holds.
 */
export function githubSlug(text: string): string {
  return text.toLowerCase().replaceAll(DROPPED, '').replaceAll(' ', '-')
}

/** Reads the text GitHub includes in a heading anchor. */
function headingText(markdown: MarkdownRenderer, tokens: Tokens): string {
  return tokens
    .map(token =>
      token.type === 'text'
        ? markdown.utils.unescapeAll(token.content)
        : token.type === 'code_inline'
          ? token.content
          : token.type === 'emoji'
            ? token.markup
            : token.type === 'footnote_ref'
              ? String(token.meta.id + 1)
              : ''
    )
    .join('')
}

/**
 * Names each link in the Markdown files `guides` whose fragment matches no
 * heading or raw anchor in the file it leads to, each beside the file and line
 * holding it. A link is a Markdown link or a raw `<a>`, each path in `guides`
 * is relative to the root of the repository holding the module at `metaUrl`,
 * a link whose address is a fragment alone leads to the file holding it, a link
 * opening on `/` is relative to the repository root as on GitHub, and a link
 * opening on `//` is external.
 */
export async function strayFragments(guides: string[], metaUrl: string): Promise<string[]> {
  const root = repoRoot(metaUrl)
  disposeMdItInstance()
  try {
    const markdown: MarkdownRenderer = await createMarkdownRenderer(docsDir(metaUrl), {
      anchor: {
        getTokensText: tokens => headingText(markdown, tokens),
        slugify: githubSlug
      },
      attrs: false,
      config: md => {
        md.inline.ruler.disable('footnoteInline')
      },
      emoji: { shortcuts: {} }
    })
    const parse = (file: string): Tokens => markdown.parse(fs.readFileSync(path.join(root, file), 'utf8'), {})
    const written = new Map<string, Set<string>>()
    const writtenIn = (file: string): Set<string> =>
      written.getOrInsertComputed(file, () =>
        fs.existsSync(path.join(root, file)) ? fragmentsOf(parse(file)) : new Set()
      )

    return guides.flatMap(guide =>
      parse(guide).flatMap(block =>
        [block, ...(block.children ?? [])]
          .flatMap(token => (token.type === 'link_open' ? [token.attrGet('href') ?? ''] : matched(token, RAW_LINK)))
          .filter(href => href.includes('#') && !URL.canParse(href) && !href.startsWith('//'))
          .flatMap(href => {
            const url = href.startsWith('/')
              ? new URL(`.${href}`, pathToFileURL(`${root}/`))
              : new URL(href, pathToFileURL(path.join(root, guide)))
            const target = path.relative(root, fileURLToPath(url))
            return !target.endsWith('.md') || writtenIn(target).has(decodeURIComponent(url.hash.slice(1)))
              ? []
              : [
                  `${guide}:${(block.map?.[0] ?? 0) + 1}: \`${href}\` ` +
                    `names no heading GitHub writes in \`${target}\``
                ]
          })
      )
    )
  } finally {
    disposeMdItInstance()
  }
}
