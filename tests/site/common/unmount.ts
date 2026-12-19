import { disableAutoUnmount, enableAutoUnmount } from '@vue/test-utils'
import { afterAll, afterEach }                 from 'vitest'

disableAutoUnmount()
enableAutoUnmount(afterEach)

afterAll(() => {
  if (typeof document !== 'undefined') document.body.replaceChildren()
})
