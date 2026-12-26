import { type VueWrapper, mount } from '@vue/test-utils'
import type { Component } from 'vue'

import { type Browser, browser } from './browser.ts'

/**
 * A chart of the rules page mounted over the stand-in browser, beside the
 * stand-ins, the box it draws into, and what sets the box's width.
 */
export interface Charted {
  host: HTMLElement
  stand: Browser
  widen: (width: number) => void
  widget: VueWrapper
}

/**
 * Mounts `component` into the document at `width` pixels across, its motion
 * running or standing still for a reader who prefers reduced motion, and
 * returns it beside what moves every box to another width and draws it again
 * on the next frame.
 */
export function charted(component: Component, width: number, reduced = false): Charted {
  const stand = browser(reduced)
  const widget = mount(component, { attachTo: document.body })
  const host = widget.element as HTMLElement
  const widen = (next: number): void => {
    stand.reflow(undefined, next)
    stand.frames.run(1)
  }
  widen(width)
  return { host, stand, widen, widget }
}

/**
 * Presses `key` on `target`, returning whether the chart took it over from the
 * browser.
 */
export function press(target: Element, key: string): boolean {
  const pressed = new KeyboardEvent('keydown', { bubbles: true, cancelable: true, key })
  target.dispatchEvent(pressed)
  return pressed.defaultPrevented
}

/**
 * Measures how far the end of `node`'s words falls from its start, at the
 * advance of 0.6 of its size that every glyph of the site's monospace face
 * takes.
 */
const across = (node: Element): number => node.textContent.length * 0.6 * Number(node.getAttribute('font-size'))

/**
 * Finds where `node`'s words start, from its `x` and its anchor.
 */
const startOf = (node: Element): number =>
  Number(node.getAttribute('x')) - (node.getAttribute('text-anchor') === 'end' ? across(node) : 0)

/**
 * Measures the room between the end of `angle` and the start of the nearest
 * words after it on its line.
 */
export const roomAfter = (angle: Element, texts: readonly Element[]): number =>
  Math.min(
    ...texts
      .filter(text => text.getAttribute('y') === angle.getAttribute('y') && startOf(text) > startOf(angle))
      .map(text => startOf(text))
  ) -
  startOf(angle) -
  across(angle)

/**
 * Reads the widths of the track and the bar drawn in `color`.
 */
export const barsOf = ({ host }: Charted, color: string): number[] =>
  [...host.querySelectorAll('rect')]
    .filter(rect => rect.style.getPropertyValue('fill') === color && rect.getAttribute('rx') === '2')
    .map(rect => Number(rect.getAttribute('width')))

/**
 * Reads the path of the full ring and of the lighter ring past the first
 * drone's turn, for each rule.
 */
export const arcs = ({ host }: Charted): [string, string][] =>
  [...host.querySelectorAll('g.rules-fade')]
    .filter(group => group.querySelector('path'))
    .map(group => {
      const paths = [...group.querySelectorAll('path')].map(path => path.getAttribute('d') ?? '')
      return [paths[1]!, paths[3]!]
    })

/**
 * Finds the x of the dial's center, where the marker of the first drone's
 * turn starts.
 */
export const centerOf = ({ host }: Charted): number =>
  Number(
    [...host.querySelectorAll('path')]
      .map(path => path.getAttribute('d')!)
      .find(d => d.includes(' L'))!
      .slice(1)
      .split(',')[0]
  )

/**
 * Reads the x of every point the chart's paths pass through.
 */
export const xsOf = ({ host }: Charted): number[] =>
  [
    ...[...host.querySelectorAll('path')]
      .map(path => path.getAttribute('d') ?? '')
      .join(' ')
      .matchAll(/(-?[\d.]+),-?[\d.]+/gu)
  ].map(([, x]) => Number(x))
