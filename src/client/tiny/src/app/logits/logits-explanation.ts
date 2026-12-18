import { NamedTensor } from '../api/models';
import { CHECK_TOLERANCE } from '../attention/score-explanation';
import { Checked } from '../ffn/ffn-explanation';

/** Mirrors TensorOps.LayerNormEpsilon in Llm.Core; the API does not report it. */
export const LAYER_NORM_EPSILON = 1e-5;

export interface FinalNorm {
  /** The vector of the position before the norm. */
  readonly input: readonly number[];
  readonly mean: number;
  /** Divided by the number of values, not one less. */
  readonly variance: number;
  readonly centered: number;
  readonly normalized: number;
  readonly gain: number;
  readonly bias: number;
  readonly result: Checked;
}

export interface LogitTerm {
  readonly input: number;
  readonly weight: number;
  readonly product: number;
}

export interface Logit {
  readonly terms: readonly LogitTerm[];
  readonly sum: number;
  readonly result: Checked;
}

function check(computed: number, traced: number): Checked {
  return { computed, traced, matches: Math.abs(computed - traced) <= CHECK_TOLERANCE };
}

/** The values of one position, or null when the tensor does not have them. */
export function positionRow(
  tensors: readonly NamedTensor[],
  name: string,
  size: number,
  position: number,
): readonly number[] | null {
  const values = tensors.find((t) => t.name === name)?.values;
  if (!values || size < 1 || position < 0 || values.length < (position + 1) * size) return null;
  return values.slice(position * size, (position + 1) * size);
}

/** ln_f is the LayerNorm of block0.resid2. */
export function explainFinalNorm(
  trace: readonly NamedTensor[],
  weights: readonly NamedTensor[],
  dModel: number,
  position: number,
  dimension: number,
): FinalNorm | null {
  return explainLayerNorm(trace, weights, 'block0.resid2', 'ln_f', dModel, position, dimension);
}

/**
 * out[d] = (x[d] - mean) / sqrt(variance + epsilon) * gain[d] + bias[d], with x the traced inputName
 * vector and gain and bias the weights named after outputName.
 */
export function explainLayerNorm(
  trace: readonly NamedTensor[],
  weights: readonly NamedTensor[],
  inputName: string,
  outputName: string,
  dModel: number,
  position: number,
  dimension: number,
): FinalNorm | null {
  const input = positionRow(trace, inputName, dModel, position);
  const output = positionRow(trace, outputName, dModel, position);
  const gain = weights.find((t) => t.name === `${outputName}.gain`)?.values[dimension];
  const bias = weights.find((t) => t.name === `${outputName}.bias`)?.values[dimension];
  if (!input || !output || gain === undefined || bias === undefined || dimension < 0 || dimension >= dModel) {
    return null;
  }
  const mean = input.reduce((a, v) => a + v, 0) / dModel;
  const variance = input.reduce((a, v) => a + (v - mean) ** 2, 0) / dModel;
  const centered = input[dimension] - mean;
  const normalized = centered / Math.sqrt(variance + LAYER_NORM_EPSILON);
  return {
    input, mean, variance, centered, normalized, gain, bias,
    result: check(normalized * gain + bias, output[dimension]),
  };
}

/** logits[c] = sum over d of ln_f[d] * tok_emb[c][d], with tok_emb row-major [vocabulary x dModel]. No bias. */
export function explainLogit(
  trace: readonly NamedTensor[],
  weights: readonly NamedTensor[],
  dModel: number,
  vocabSize: number,
  position: number,
  character: number,
): Logit | null {
  const input = positionRow(trace, 'ln_f', dModel, position);
  const logits = positionRow(trace, 'logits', vocabSize, position);
  const table = weights.find((t) => t.name === 'tok_emb')?.values;
  if (!input || !logits || !table || table.length < vocabSize * dModel) return null;
  if (character < 0 || character >= vocabSize) return null;
  const terms = input.map((x, d) => {
    const weight = table[character * dModel + d];
    return { input: x, weight, product: x * weight };
  });
  const sum = terms.reduce((a, t) => a + t.product, 0);
  return { terms, sum, result: check(sum, logits[character]) };
}

/** Rank (1 is highest) of each of the `count` highest values; the others have no entry. */
export function topRanks(values: readonly number[], count = 3): ReadonlyMap<number, number> {
  const order = values.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0] || a[1] - b[1]);
  return new Map(order.slice(0, count).map(([, i], rank) => [i, rank + 1]));
}
