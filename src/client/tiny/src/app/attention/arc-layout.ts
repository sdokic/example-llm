/** Pure geometry for the attention arc diagram. No model values are computed. */

/** Horizontal distance between positions: wide enough that labels such as "␣15" never overlap. */
export const SPACING = 48;
const PAD = 28;
/** Extra height of an arc per position of distance; also the vertical gap between printed weights. */
const RISE = 24;
const SELF_RISE = 28;
const BASE_RISE = 40;
export const MIN_WIDTH = 1;
const WIDTH_RANGE = 11;
/** Weights from here up are printed on the diagram; all of them are available as text. */
export const PRINT_THRESHOLD = 0.05;

export interface ArcNode {
  readonly position: number;
  readonly x: number;
  /** After the reading position: it cannot be looked at. */
  readonly later: boolean;
}

export interface Arc {
  readonly position: number;
  readonly weight: number;
  readonly path: string;
  readonly width: number;
  readonly labelX: number;
  readonly labelY: number;
  readonly printed: boolean;
}

export interface ArcLayout {
  readonly width: number;
  readonly height: number;
  /** y of the line the arcs start and end on. */
  readonly baseline: number;
  readonly nodes: readonly ArcNode[];
  readonly arcs: readonly Arc[];
}

/** Stroke width for a weight. The same scale in every head. */
export function strokeWidth(weight: number): number {
  return MIN_WIDTH + Math.min(1, Math.max(0, weight)) * WIDTH_RANGE;
}

const xOf = (position: number) => PAD + position * SPACING;

/** Layout of one head for one reading position; weights is the row-major [size][size] tensor. */
export function arcLayout(weights: readonly number[], size: number, row: number): ArcLayout {
  // A cubic curve with both control points at height h reaches 0.75 h.
  const rise = (distance: number) => (distance === 0 ? SELF_RISE : BASE_RISE + distance * RISE);
  const baseline = Math.max(rise(row), rise(0)) * 0.75 + 20;
  const nodes = Array.from({ length: size }, (_, p) => ({ position: p, x: xOf(p), later: p > row }));
  const from = xOf(row);
  const arcs = Array.from({ length: row + 1 }, (_, p) => {
    const distance = row - p;
    const weight = weights[row * size + p];
    const to = xOf(p);
    const top = baseline - rise(distance);
    // The arc to itself is a small loop above the node.
    const [start, end, c1, c2] =
      distance === 0 ? [from - 6, from + 6, from - 18, from + 18] : [from, to, from, to];
    return {
      position: p,
      weight,
      path: `M ${start} ${baseline} C ${c1} ${top} ${c2} ${top} ${end} ${baseline}`,
      width: strokeWidth(weight),
      labelX: (from + to) / 2,
      labelY: baseline - rise(distance) * 0.75 - 3,
      printed: weight >= PRINT_THRESHOLD,
    };
  });
  return { width: xOf(size - 1) + PAD, height: baseline + 40, baseline, nodes, arcs };
}
