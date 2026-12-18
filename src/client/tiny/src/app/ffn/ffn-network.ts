import { NamedTensor } from '../api/models';

export type NetworkColumn = 'in' | 'hidden' | 'out';

export interface NetworkNode {
  readonly column: NetworkColumn;
  readonly index: number;
  readonly x: number;
  readonly y: number;
  readonly value: number;
  /** |value| relative to the largest in the same column, 0 to 1. */
  readonly strength: number;
}

export interface NetworkLine {
  readonly from: NetworkNode;
  /** The node this weight feeds: a hidden neuron (w1) or an output (w2). */
  readonly to: NetworkNode;
  readonly weight: number;
  readonly width: number;
}

export interface Network {
  readonly width: number;
  readonly height: number;
  readonly radius: number;
  readonly nodes: readonly NetworkNode[];
  readonly lines: readonly NetworkLine[];
}

const WIDTH = 360;
const ROW = 19;
const PAD = 14;
const RADIUS = 7;
const MIN_LINE = 0.2;
const MAX_LINE = 3;

/**
 * Places the feed-forward layer as three columns, with one line per weight of w1 [dModel x hidden] and
 * w2 [hidden x dModel], row-major. Layout only: values and weights are passed through. Null when data is missing.
 */
export function networkLayout(
  trace: readonly NamedTensor[],
  weights: readonly NamedTensor[],
  dModel: number,
  hidden: number,
  position: number,
): Network | null {
  if (dModel < 1 || hidden < 1 || position < 0) return null;
  const row = (name: string, size: number) => {
    const values = trace.find((t) => t.name === name)?.values.slice(position * size, (position + 1) * size);
    return values?.length === size ? values : null;
  };
  const inputs = row('block0.ln2', dModel);
  const act = row('block0.ffn.act', hidden);
  const out = row('block0.ffn.out', dModel);
  const w1 = weights.find((t) => t.name === 'block0.ffn.w1')?.values;
  const w2 = weights.find((t) => t.name === 'block0.ffn.w2')?.values;
  if (!inputs || !act || !out || !w1 || !w2) return null;
  if (w1.length < dModel * hidden || w2.length < hidden * dModel) return null;

  const height = 2 * PAD + ROW * (Math.max(dModel, hidden) - 1);
  const column = (name: NetworkColumn, x: number, values: readonly number[]): NetworkNode[] => {
    const largest = Math.max(...values.map(Math.abs)) || 1;
    const gap = (height - 2 * PAD) / values.length;
    return values.map((value, index) => ({
      column: name,
      index,
      x,
      y: PAD + gap * (index + 0.5),
      value,
      strength: Math.abs(value) / largest,
    }));
  };
  const a = column('in', PAD, inputs);
  const b = column('hidden', WIDTH / 2, act);
  const c = column('out', WIDTH - PAD, out);

  // One scale for both matrices, so their widths can be compared.
  const largest = [...w1.slice(0, dModel * hidden), ...w2.slice(0, hidden * dModel)].reduce(
    (m, w) => Math.max(m, Math.abs(w)),
    0,
  );
  const lines = (from: NetworkNode[], to: NetworkNode[], w: readonly number[]): NetworkLine[] =>
    from.flatMap((f, i) =>
      to.map((t, j) => {
        const weight = w[i * to.length + j];
        const width = MIN_LINE + (MAX_LINE - MIN_LINE) * (Math.abs(weight) / (largest || 1));
        return { from: f, to: t, weight, width };
      }),
    );

  return { width: WIDTH, height, radius: RADIUS, nodes: [...a, ...b, ...c], lines: [...lines(a, b, w1), ...lines(b, c, w2)] };
}
