import { type ChildProcess, spawn } from 'node:child_process'
import { createHash } from 'node:crypto'
import { globSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, relative, resolve } from 'node:path'

import { animate, sizeOf } from '../lib/record/webp.ts'

/**
 * The frames a second the recording keeps, the width its screenshots keep of
 * the view's own, and the quality they are encoded at.
 */
const FPS = 8
const QUALITY = 60
const SCALE = 0.8

/**
 * The frames one recording keeps: twelve seconds at `FPS` frames a second.
 */
const FRAMES = 96

/**
 * The page frames each kept frame is stepped through, so no step runs past the
 * twentieth of a second the stage counts a frame as at most.
 */
const STEPS = 3

/**
 * The files the recording is made from, as globs under the docs folder, whose
 * hashes the stamp beside the recordings holds.
 */
const SOURCES = [
  '.vitepress/config/record.ts',
  '.vitepress/lib/record/webp.ts',
  'pages/roost.md',
  'pages/public/readme/flight-*.webp',
  '.vitepress/lib/canvas/marks.ts',
  '.vitepress/lib/canvas/part.ts',
  '.vitepress/lib/canvas/stage.ts',
  '.vitepress/lib/canvas/tones.ts',
  '.vitepress/lib/common.ts',
  '.vitepress/lib/front/composite.ts',
  '.vitepress/lib/front/curve.ts',
  '.vitepress/lib/front/drawing.ts',
  '.vitepress/lib/front/flight.ts',
  '.vitepress/lib/front/flock.ts',
  '.vitepress/lib/front/flown.ts',
  '.vitepress/lib/front/heat.ts',
  '.vitepress/lib/front/launch.ts',
  '.vitepress/lib/front/lines.ts',
  '.vitepress/lib/front/plume.ts',
  '.vitepress/lib/front/pointer-heat.ts',
  '.vitepress/lib/front/radio.ts',
  '.vitepress/lib/front/ring.ts',
  '.vitepress/lib/front/sky.ts',
  '.vitepress/lib/front/slots.ts',
  '.vitepress/lib/identity.ts',
  '.vitepress/lib/rendered/composite.json',
  '.vitepress/lib/rendered/identity.json',
  '.vitepress/lib/roost/*.ts',
  '.vitepress/lib/scene.ts',
  '.vitepress/theme/roost.ts',
  '.vitepress/theme/styles/roost.css',
  'kit/src/chrome/chip.tsx',
  'kit/src/controls/radios.tsx',
  'kit/src/motion/gate.ts',
  'kit/src/motion/loop.ts',
  'kit/src/motion/timing.ts',
  'kit/src/styles/chip.css',
  'kit/src/styles/label.css',
  'kit/src/styles/radios.css'
]

/**
 * Replaces the page's clock and frame requests with ones the recording
 * advances by hand, then ends each CSS transition a step starts, so each frame
 * it keeps is one exact step of the page.
 */
const CLOCK = `(() => {
  let now = 0, next = 1, queue = new Map()
  performance.now = () => now
  window.requestAnimationFrame = callback => { queue.set(next, callback); return next++ }
  window.cancelAnimationFrame = id => { queue.delete(id) }
  window.__advance = async milliseconds => {
    now += milliseconds
    const run = [...queue.values()]
    queue.clear()
    for (const callback of run) callback(now)
    await null
    for (const one of document.getAnimations()) if (one instanceof CSSTransition) one.finish()
  }
})()`

/**
 * A box on the page, in pixels.
 */
interface Rect {
  height: number
  width: number
  x: number
  y: number
}

/**
 * Sends one command over the DevTools socket and waits for its answer.
 */
class Page {
  readonly loaded = Promise.withResolvers<void>()
  #id = 0
  readonly #pending = new Map<number, (result: any) => void>()
  readonly #socket: WebSocket

  constructor(socket: WebSocket) {
    this.#socket = socket
    socket.addEventListener('message', ({ data }) => {
      const message = JSON.parse(String(data))
      if (message.method === 'Page.loadEventFired') this.loaded.resolve()
      this.#pending.get(message.id)?.(message)
      this.#pending.delete(message.id)
    })
  }

  send(method: string, params: object = {}): Promise<any> {
    return new Promise((done, fail) => {
      this.#pending.set(++this.#id, message => {
        if (message.error) fail(new Error(message.error.message))
        else done(message.result)
      })
      this.#socket.send(JSON.stringify({ id: this.#id, method, params }))
    })
  }

  async value<T>(expression: string): Promise<T> {
    const { result, exceptionDetails } = await this.send('Runtime.evaluate', {
      expression,
      awaitPromise: true,
      returnByValue: true
    })
    if (exceptionDetails) throw new Error(exceptionDetails.exception?.description ?? exceptionDetails.text)
    return result.value
  }
}

/**
 * Waits up to ten seconds for the view to mount its canvas, then for the canvas
 * to come into view and for its labels to settle.
 */
const VIEW = `(async () => {
  const mounted = () => document.querySelector('.roost-stage canvas')
  const canvas = mounted() ?? await new Promise((resolve, reject) => {
    const observer = new MutationObserver(() => {
      if (!mounted()) return
      observer.disconnect()
      resolve(mounted())
    })
    observer.observe(document, { childList: true, subtree: true })
    AbortSignal.timeout(10_000).addEventListener('abort', () => reject(new Error('The roost did not mount')))
  })
  await document.fonts.ready
  await new Promise(resolve => {
    const observer = new IntersectionObserver(entries => {
      if (entries.some(entry => entry.isIntersecting)) {
        observer.disconnect()
        resolve()
      }
    })
    observer.observe(canvas)
  })
  await window.__advance(0)
  const { height, width, x, y } = document.querySelector('.roost').getBoundingClientRect()
  return { height, width, x, y }
})()`

/**
 * Starts a process and resolves with the first line of its output that
 * matches `ready`, along with the process.
 */
function started(
  command: string,
  args: string[],
  ready: RegExp
): Promise<{ child: ChildProcess; line: RegExpMatchArray }> {
  return new Promise((done, fail) => {
    const child = spawn(command, args, { stdio: ['ignore', 'pipe', 'pipe'] })
    const read = (chunk: Buffer): void => {
      const line = String(chunk).match(ready)
      if (line) done({ child, line })
    }
    child.on('error', fail)
    child.stdout.on('data', read)
    child.stderr.on('data', read)
    child.on('exit', code => {
      fail(new Error(`${command} exited with ${code}`))
    })
  })
}

/**
 * Keeps a screenshot of `rect` and steps the page one frame until `FRAMES`
 * frames are kept.
 */
async function capture(page: Page, rect: Rect, frames: Uint8Array[] = []): Promise<Uint8Array[]> {
  if (frames.length >= FRAMES) return frames
  const { data } = await page.send('Page.captureScreenshot', {
    clip: { ...rect, scale: SCALE },
    format: 'webp',
    quality: QUALITY
  })
  frames.push(Buffer.from(data, 'base64'))
  await page.value(`(async () => {
    for (let k = 0; k < ${STEPS}; k++) await window.__advance(${1000 / FPS / STEPS})
  })()`)
  return capture(page, rect, frames)
}

/**
 * Records one scheme's flight as an animated WebP.
 */
async function record(browser: string, origin: string, scheme: 'dark' | 'light'): Promise<Uint8Array> {
  const { child, line } = await started(
    browser,
    [
      '--headless=new',
      '--mute-audio',
      '--force-color-profile=srgb',
      '--hide-scrollbars',
      '--remote-debugging-port=0',
      `--user-data-dir=${mkdtempSync(join(tmpdir(), 'thermur-record-'))}`,
      'about:blank'
    ],
    /ws:\/\/127\.0\.0\.1:(\d+)\//u
  )
  try {
    const target = await (await fetch(`http://127.0.0.1:${line[1]}/json/new?about:blank`, { method: 'PUT' })).json()
    const socket = new WebSocket(target.webSocketDebuggerUrl)
    await new Promise<void>(open => {
      socket.addEventListener('open', () => {
        open()
      })
    })
    const page = new Page(socket)
    await page.send('Emulation.setDeviceMetricsOverride', {
      deviceScaleFactor: 1,
      height: 900,
      mobile: false,
      width: 1080
    })
    await page.send('Page.addScriptToEvaluateOnNewDocument', {
      source: `localStorage.setItem('vitepress-theme-appearance', '${scheme}');${CLOCK}`
    })
    await page.send('Page.enable')
    await page.send('Page.navigate', { url: `${origin}/roost` })
    await page.loaded.promise
    const rect = await page.value<Rect>(VIEW)
    const frames = await capture(page, rect)
    if (Buffer.from(frames[0]!).equals(frames.at(-1)!)) throw new Error('The roost did not move')
    return animate(frames, sizeOf(frames[0]!), 1000 / FPS)
  } finally {
    child.kill()
  }
}

/**
 * Writes the stamp: one line for each source, its SHA-256 beside its path
 * from the repository's root.
 */
function stamp(docs: string): string {
  return SOURCES.flatMap(pattern => globSync(pattern, { cwd: docs }).toSorted())
    .map(
      file =>
        `${createHash('sha256')
          .update(readFileSync(join(docs, file)))
          .digest('hex')}  docs/${file}\n`
    )
    .join('')
}

const docs = resolve(import.meta.dirname, '../..')
const out = join(docs, 'pages/public/readme')
const port = 4173
const browser =
  process.env.CHROMIUM ??
  globSync(`${process.env.PLAYWRIGHT_BROWSERS_PATH ?? '/ms-playwright'}/chromium-*/chrome-linux*/chrome`)[0]
if (!browser) throw new Error('No Chromium found: set CHROMIUM to its path')
const { child: server, line } = await started(
  join(docs, 'node_modules/.bin/vitepress'),
  ['preview', '--port', String(port)],
  /localhost:\d+/u
)
try {
  const [light, dark] = await Promise.all(
    (['light', 'dark'] as const).map(scheme => record(browser, `http://${line[0]}`, scheme))
  )
  writeFileSync(join(out, 'flight-light.webp'), light!)
  writeFileSync(join(out, 'flight-dark.webp'), dark!)
  writeFileSync(join(out, 'flight.stamp'), stamp(docs))
  console.log(`Recorded ${relative(docs, out)}/flight-{light,dark}.webp`)
} finally {
  server.kill()
}
