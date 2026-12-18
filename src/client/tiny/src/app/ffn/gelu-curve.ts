import { gelu } from './ffn-explanation';

export const PLOT = { width: 320, height: 200, pad: 14 } as const;

export interface CurveLayout {
  /** Polyline points of the GELU curve. */
  readonly line: string;
  readonly points: readonly { readonly x: number; readonly y: number }[];
  /** Pixel position of x = 0 and y = 0 (the axes). */
  readonly zeroX: number;
  readonly zeroY: number;
  /** The x axis runs from -range to +range. */
  readonly range: number;
}

/** Places the curve and the (before, after) points of one position. The range grows to hold every point. */
export function curveLayout(pre: readonly number[], act: readonly number[], samples = 80): CurveLayout {
  const range = Math.ceil(Math.max(3, ...pre.map(Math.abs)));
  const curve = Array.from({ length: samples + 1 }, (_, i) => -range + (2 * range * i) / samples);
  const ys = [...curve.map(gelu), ...act];
  const min = Math.min(0, ...ys);
  const max = Math.max(0, ...ys);
  const { width, height, pad } = PLOT;
  const px = (x: number) => pad + ((x + range) / (2 * range)) * (width - 2 * pad);
  const py = (y: number) => height - pad - ((y - min) / (max - min || 1)) * (height - 2 * pad);
  return {
    line: curve.map((x) => `${px(x).toFixed(1)},${py(gelu(x)).toFixed(1)}`).join(' '),
    points: pre.map((x, i) => ({ x: px(x), y: py(act[i]) })),
    zeroX: px(0),
    zeroY: py(0),
    range,
  };
}
