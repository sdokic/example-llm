import { ModelConfig, NamedTensor } from '../api/models';
import { CHECK_TOLERANCE } from './score-explanation';

export interface SoftmaxPosition {
  readonly position: number;
  readonly masked: boolean;
  /** Masked score from the trace; null for a later position (the model's finite stand-in is never shown). */
  readonly score: number | null;
  /** exp(score - max); 0 for a later position. */
  readonly exp: number;
  /** The weight the model reported. */
  readonly weight: number;
}

export interface WeightedValue {
  readonly position: number;
  readonly weight: number;
  readonly value: readonly number[];
  readonly product: readonly number[];
}

export interface HeadExample {
  readonly head: number;
  readonly positions: readonly SoftmaxPosition[];
  readonly max: number;
  readonly expSum: number;
  readonly weightsMatch: boolean;
  /** weight × value vector for the positions up to the reading position. */
  readonly terms: readonly WeightedValue[];
  /** The head output the model reported. */
  readonly output: readonly number[];
  readonly outputMatches: boolean;
  /** The model reported zeros although the weighted sum is not zero: the head was switched off. */
  readonly switchedOff: boolean;
}

export interface OutputColumn {
  readonly terms: readonly { readonly h: number; readonly w: number; readonly product: number }[];
  readonly sum: number;
  /** block0.attn.out as the model reported it. */
  readonly traced: number;
  readonly matches: boolean;
}

export interface AttentionExample {
  readonly row: number;
  readonly heads: readonly HeadExample[];
  readonly concat: readonly number[];
  readonly concatMatches: boolean;
  /** One entry per output dimension. */
  readonly columns: readonly OutputColumn[];
}

const close = (a: number, b: number) => Math.abs(a - b) <= CHECK_TOLERANCE;

/**
 * Worked example of attention for one reading position. Results shown to the user are the traced ones; the
 * arithmetic here only shows the steps and checks them. Returns null when a needed tensor is missing or short.
 */
export function attentionExample(
  trace: readonly NamedTensor[],
  weights: readonly NamedTensor[],
  config: ModelConfig,
  size: number,
  row: number,
): AttentionExample | null {
  const { heads, headSize, dModel } = config;
  if (row < 0 || row >= size || heads * headSize !== dModel) return null;
  const get = (list: readonly NamedTensor[], name: string, length: number) => {
    const t = list.find((x) => x.name === name);
    return t && t.values.length >= length ? t.values : null;
  };
  const concatAll = get(trace, 'block0.attn.concat', size * dModel);
  const outAll = get(trace, 'block0.attn.out', size * dModel);
  const wo = get(weights, 'block0.attn.wo', dModel * dModel);
  if (!concatAll || !outAll || !wo) return null;

  const headExamples: HeadExample[] = [];
  for (let head = 0; head < heads; head++) {
    const prefix = `block0.attn.head${head}.`;
    const scores = get(trace, prefix + 'masked_scores', size * size);
    const attn = get(trace, prefix + 'weights', size * size);
    const v = get(trace, prefix + 'v', size * headSize);
    const out = get(trace, prefix + 'output', size * headSize);
    if (!scores || !attn || !v || !out) return null;

    // Later positions are decided by position, and take no part in the maximum or the sum.
    const max = Math.max(...scores.slice(row * size, row * size + row + 1));
    const positions: SoftmaxPosition[] = Array.from({ length: size }, (_, c) => {
      const masked = c > row;
      const score = masked ? null : scores[row * size + c];
      return {
        position: c,
        masked,
        score,
        exp: score === null ? 0 : Math.exp(score - max),
        weight: attn[row * size + c],
      };
    });
    const expSum = positions.reduce((a, p) => a + p.exp, 0);

    const terms: WeightedValue[] = positions.slice(0, row + 1).map((p) => {
      const value = v.slice(p.position * headSize, (p.position + 1) * headSize);
      return { position: p.position, weight: p.weight, value, product: value.map((x) => p.weight * x) };
    });
    const sums = Array.from({ length: headSize }, (_, d) => terms.reduce((a, t) => a + t.product[d], 0));
    const output = out.slice(row * headSize, (row + 1) * headSize);
    const switchedOff = output.every((x) => x === 0) && sums.some((x) => !close(x, 0));

    headExamples.push({
      head,
      positions,
      max,
      expSum,
      weightsMatch: positions.every((p) => close(p.exp / expSum, p.weight)),
      terms,
      output,
      outputMatches: switchedOff || sums.every((x, d) => close(x, output[d])),
      switchedOff,
    });
  }

  const concat = concatAll.slice(row * dModel, (row + 1) * dModel);
  const joined = headExamples.flatMap((h) => h.output);
  const columns: OutputColumn[] = Array.from({ length: dModel }, (_, j) => {
    // out = H · W_O: element j uses column j of W_O (row-major [dModel][dModel]).
    const terms = concat.map((h, i) => ({ h, w: wo[i * dModel + j], product: h * wo[i * dModel + j] }));
    const sum = terms.reduce((a, t) => a + t.product, 0);
    const traced = outAll[row * dModel + j];
    return { terms, sum, traced, matches: close(sum, traced) };
  });

  return {
    row,
    heads: headExamples,
    concat,
    concatMatches: joined.every((x, i) => close(x, concat[i])),
    columns,
  };
}
