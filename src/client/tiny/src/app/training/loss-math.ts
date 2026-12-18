import { LossPoint } from './training.store';

/** Size of the chart's drawing area, in SVG units. The SVG scales to its container. */
export const CHART = { width: 480, height: 240, left: 44, right: 12, top: 12, bottom: 34 } as const;

export interface Tick {
  readonly value: number;
  readonly position: number;
}

export interface Pixel {
  readonly x: number;
  readonly y: number;
}

export interface ChartGeometry {
  readonly plot: { readonly left: number; readonly right: number; readonly top: number; readonly bottom: number };
  /** `x,y x,y ...` for an SVG polyline. */
  readonly training: string;
  readonly validation: string;
  readonly trainingPoints: readonly Pixel[];
  readonly validationPoints: readonly Pixel[];
  readonly referenceY: number | null;
  readonly xTicks: readonly Tick[];
  readonly yTicks: readonly Tick[];
  readonly yMax: number;
  readonly xMax: number;
}

/**
 * Maps steps and losses to pixel positions. This only scales values the server sent into the drawing area (the one piece of
 * arithmetic in the training section, like grid-math.ts for the heatmaps). The vertical axis starts at 0.
 */
export function chartGeometry(
  points: readonly LossPoint[],
  reference: number | null,
  totalSteps: number,
): ChartGeometry {
  const plot = {
    left: CHART.left,
    right: CHART.width - CHART.right,
    top: CHART.top,
    bottom: CHART.height - CHART.bottom,
  };
  const lastStep = points.at(-1)?.step ?? 0;
  const xMax = Math.max(totalSteps, lastStep, 1);

  let highest = reference ?? 0;
  for (const p of points) highest = Math.max(highest, p.training, p.validation);
  const tickStep = highest <= 2 ? 0.5 : 1;
  const yMax = Math.max(tickStep, Math.ceil(highest / tickStep) * tickStep);

  const x = (step: number) => plot.left + (step / xMax) * (plot.right - plot.left);
  const y = (loss: number) => plot.bottom - (loss / yMax) * (plot.bottom - plot.top);

  const trainingPoints = points.map((p) => ({ x: x(p.step), y: y(p.training) }));
  const validationPoints = points.map((p) => ({ x: x(p.step), y: y(p.validation) }));
  const path = (list: readonly Pixel[]) => list.map((q) => `${q.x.toFixed(1)},${q.y.toFixed(1)}`).join(' ');

  const yTicks: Tick[] = [];
  // Keep ordinary unit/half-unit ticks, but bound the work for very large reported losses.
  const intervals = Math.min(8, Math.round(yMax / tickStep));
  for (let i = 0; i <= intervals; i++) {
    const value = (i / intervals) * yMax;
    yTicks.push({ value, position: y(value) });
  }
  const xTicks: Tick[] = [];
  for (let i = 0; i <= 4; i++) {
    const value = Math.round((xMax * i) / 4);
    xTicks.push({ value, position: x(value) });
  }

  return {
    plot,
    training: path(trainingPoints),
    validation: path(validationPoints),
    trainingPoints,
    validationPoints,
    referenceY: reference === null ? null : y(reference),
    xTicks,
    yTicks,
    yMax,
    xMax,
  };
}

/**
 * Plain-language description of the recorded points: latest values, first value, lowest validation loss and how validation
 * compares with training. Comparisons and subtraction only.
 */
export function describeLoss(points: readonly LossPoint[], reference: number | null): string {
  const last = points.at(-1);
  if (!last) return 'No loss values yet.';
  const f = (v: number) => v.toFixed(4);
  let text = `At step ${last.step}: training loss ${f(last.training)}, validation loss ${f(last.validation)}.`;
  const first = points[0];
  if (points.length > 1) {
    text += ` At step ${first.step} they were ${f(first.training)} and ${f(first.validation)}.`;
    let best = first;
    for (const p of points) if (p.validation < best.validation) best = p;
    text += ` Lowest validation loss ${f(best.validation)} at step ${best.step}.`;
  }
  const gap = last.validation - last.training;
  if (gap > 0.005) text += ` Validation is above training by ${f(gap)}.`;
  else if (gap < -0.005) text += ` Validation is below training by ${f(-gap)}.`;
  else text += ' Validation and training are about equal.';
  if (reference !== null) text += ` A uniform guess has loss ${f(reference)}.`;
  return text;
}
