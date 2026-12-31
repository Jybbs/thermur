import { Window } from 'happy-dom'

import label from '../../../docs/kit/src/styles/label.css?raw'

/**
 * The face, weight, spacing, and case every control's label is set at.
 */
export const CONTROL_LABEL = {
  'font-family': 'var(--vp-font-family-mono)',
  'font-weight': '500',
  'letter-spacing': '0.1em',
  'text-transform': 'uppercase'
} as const

/**
 * Opens a page holding the stylesheet whose text is `sheet`, for a reader who
 * prefers reduced motion where `reduced` holds.
 */
function opened(sheet: string, reduced: boolean = false): { document: Document; style: HTMLStyleElement } {
  const motion = reduced ? 'reduce' : 'no-preference'
  const { document } = new Window({ settings: { device: { prefersReducedMotion: motion } } })
  const style = document.createElement('style')
  style.textContent = sheet
  document.head.append(style)
  return { document: document as unknown as Document, style: style as unknown as HTMLStyleElement }
}

/**
 * Reads the computed value of `property` on the element `selector` finds in
 * `html`, once the stylesheet whose text is `sheet` is loaded, for a reader who
 * prefers reduced motion where `reduced` holds.
 */
export function computed(
  html: string,
  property: string,
  selector: string,
  sheet: string,
  reduced: boolean = false
): string {
  const { document } = opened(sheet, reduced)
  document.body.innerHTML = html
  return document.defaultView!.getComputedStyle(document.querySelector(selector)!).getPropertyValue(property)
}

/**
 * Reads the value the stylesheet whose text is `sheet` declares for `property`
 * in the rule whose selector list is `selector`, for a state such as `:active`
 * that no computed style reaches.
 */
export function declared(property: string, selector: string, sheet: string): string {
  const rules = held(sheet) as CSSStyleRule[]
  return rules.find(rule => rule.selectorText?.replaceAll(/\s+/gu, ' ') === selector)!.style.getPropertyValue(property)
}

/**
 * Lists every style rule in `list`, those inside an at-rule such as `@media`
 * included.
 */
function flattened(list: CSSRuleList): CSSStyleRule[] {
  return [...list].flatMap(rule =>
    'selectorText' in rule
      ? [rule as CSSStyleRule]
      : 'cssRules' in rule
        ? flattened((rule as CSSGroupingRule).cssRules)
        : []
  )
}

/**
 * Lists the rules the stylesheet whose text is `sheet` holds at its top level,
 * leaving those inside an at-rule such as `@media` within it.
 */
export function held(sheet: string): CSSRule[] {
  return [...opened(sheet).style.sheet!.cssRules]
}

/**
 * Reads the face, weight, spacing, and case `element` is set in, each from its
 * inline style where it sets one and otherwise from the kit's label rule, or
 * nothing where none of the rule's selectors matches it.
 */
export function labeled(element: SVGElement): Record<string, string> {
  const [rule] = styled(label)
  const keys = Object.keys(CONTROL_LABEL)
  return element.matches(rule!.selectorText)
    ? Object.fromEntries(
        keys.map(key => [key, element.style.getPropertyValue(key) || rule!.style.getPropertyValue(key)])
      )
    : {}
}

/**
 * Lists every style rule the stylesheet whose text is `sheet` holds, those
 * inside an at-rule such as `@media` included.
 */
export function styled(sheet: string): CSSStyleRule[] {
  return flattened(opened(sheet).style.sheet!.cssRules)
}

/**
 * A declaration's text and the line it opens on.
 */
interface Declaration {
  line: number
  text: string
}

/**
 * Lists the line and text of every declaration that stands alone in its block,
 * as the sheet whose text is `sheet` writes it.
 */
export function lone(sheet: string): Declaration[] {
  const text = sheet.replaceAll(/\/\*[\s\S]*?\*\//gu, comment => comment.replaceAll(/[^\n]/gu, ' '))
  const blocks = [[] as Declaration[]]
  const found = [] as Declaration[]
  let parens = 0
  let start = 0

  const declare = (end: number): void => {
    const body = text.slice(start, end)
    if (body.trim() !== '') {
      const first = start + body.length - body.trimStart().length
      blocks.at(-1)!.push({ line: text.slice(0, first).split('\n').length, text: body.trim() })
    }
    start = end + 1
  }

  for (const [index, char] of text.split('').entries()) {
    parens += char === '(' ? 1 : char === ')' ? -1 : 0
    if (parens > 0) continue
    if (char === '{') {
      blocks.push([])
      start = index + 1
    } else if (char === ';') {
      declare(index)
    } else if (char === '}') {
      declare(index)
      const [only, ...rest] = blocks.pop()!
      if (only !== undefined && rest.length === 0) found.push(only)
    }
  }
  return found
}
