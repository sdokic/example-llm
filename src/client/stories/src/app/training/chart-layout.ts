/** Layout helpers for the SVG charts: where a value sits on the drawing, and which ticks to label. No model math. */

export interface Frame {
  width: number;
  height: number;
  left: number;
  right: number;
  top: number;
  bottom: number;
}

export const LOSS_FRAME: Frame = { width: 640, height: 320, left: 54, right: 16, top: 14, bottom: 44 };
export const LR_FRAME: Frame = { width: 640, height: 200, left: 64, right: 16, top: 14, bottom: 44 };

/** Maps a value of [domainMin, domainMax] to [rangeStart, rangeEnd]. */
export function scale(value: number, domainMin: number, domainMax: number, rangeStart: number, rangeEnd: number): number {
  if (domainMax === domainMin) return rangeStart;
  return rangeStart + ((value - domainMin) / (domainMax - domainMin)) * (rangeEnd - rangeStart);
}

export function xOf(frame: Frame, step: number, maxStep: number): number {
  return scale(step, 0, maxStep, frame.left, frame.width - frame.right);
}

export function yOf(frame: Frame, value: number, max: number): number {
  return scale(value, 0, max, frame.height - frame.bottom, frame.top);
}

/** A readable step between ticks (1, 2, 5 times a power of ten) giving about `count` ticks from 0 to `max`. */
export function niceStep(max: number, count: number): number {
  const rough = max / Math.max(1, count);
  // The power of ten at or below `rough`, found by stepping (no logarithm: this is layout, not model math).
  let power = 1;
  while (power * 10 <= rough) power *= 10;
  while (power > rough) power /= 10;
  const unit = rough / power;
  const factor = unit <= 1 ? 1 : unit <= 2 ? 2 : unit <= 5 ? 5 : 10;
  return factor * power;
}

/** Tick values 0, step, 2 step, ... up to and including `max` (the last one may be below it). */
export function ticks(max: number, count: number): number[] {
  const step = niceStep(max, count);
  const out: number[] = [];
  for (let v = 0; v <= max + step * 1e-9; v += step) out.push(Number(v.toPrecision(12)));
  return out;
}

/** The smallest tick-friendly maximum that holds `value`. */
export function niceMax(value: number, count: number): number {
  const step = niceStep(value, count);
  return Math.ceil(value / step) * step;
}

/** Index of the row whose x position is nearest to `x`. Rows are in step order. */
export function nearestIndex(xs: readonly number[], x: number): number {
  let best = 0;
  for (let i = 1; i < xs.length; i++) {
    if (Math.abs(xs[i] - x) < Math.abs(xs[best] - x)) best = i;
  }
  return best;
}

/** SVG polyline points for a list of [x, y] pairs. */
export function points(pairs: readonly (readonly [number, number])[]): string {
  return pairs.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(' ');
}
