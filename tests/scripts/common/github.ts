import type { Answer } from '#scripts/gh.ts'

/**
 * A `gh` call that exits with `code`, printing `stdout` and `stderr`.
 */
export const answer = (code = 0, stdout = '', stderr = ''): Answer => ({ code, stderr, stdout })

/**
 * A successful `gh` call printing `body` as JSON.
 */
export const found = (body: unknown) => answer(0, JSON.stringify(body))

/**
 * A `gh` call GitHub answered with a 404.
 */
export const missing = () => answer(1, '', 'gh: Not Found (HTTP 404)')
