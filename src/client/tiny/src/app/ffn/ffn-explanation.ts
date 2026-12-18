import { NamedTensor } from '../api/models';
import { CHECK_TOLERANCE } from '../attention/score-explanation';

export interface FfnTerm {
  readonly input: number;
  readonly weight: number;
  readonly product: number;
}

export interface Checked {
  /** Recomputed here only to show the steps. */
  readonly computed: number;
  /** The number the model reported. */
  readonly traced: number;
  readonly matches: boolean;
}

export interface FfnSum {
  readonly terms: readonly FfnTerm[];
  readonly sum: number;
  readonly bias: number;
  /** sum + bias against the trace. */
  readonly result: Checked;
}

export interface FfnNeuron extends FfnSum {
  /** GELU of the traced pre-activation against the traced activation. */
  readonly gelu: Checked;
}

/** GELU, tanh approximation, as in Llm.Core. Used to draw the curve and check the trace. */
export function gelu(x: number): number {
  return 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x * x * x)));
}

function check(computed: number, traced: number): Checked {
  return { computed, traced, matches: Math.abs(computed - traced) <= CHECK_TOLERANCE };
}

/**
 * result[position][index] = sum over i of input[position][i] * W[i][index] + bias[index], with W row-major
 * [inputs x outputs]. Returns null when a value is missing.
 */
function weightedSum(
  trace: readonly NamedTensor[],
  weights: readonly NamedTensor[],
  names: { input: string; w: string; b: string; result: string },
  inputs: number,
  outputs: number,
  position: number,
  index: number,
): FfnSum | null {
  const x = trace.find((t) => t.name === names.input)?.values;
  const y = trace.find((t) => t.name === names.result)?.values;
  const w = weights.find((t) => t.name === names.w)?.values;
  const b = weights.find((t) => t.name === names.b)?.values;
  if (!x || !y || !w || !b || inputs < 1 || position < 0 || index < 0 || index >= outputs) return null;
  if (x.length < (position + 1) * inputs || y.length < (position + 1) * outputs) return null;
  if (w.length < inputs * outputs || b.length < outputs) return null;
  const terms = Array.from({ length: inputs }, (_, i) => {
    const input = x[position * inputs + i];
    const weight = w[i * outputs + index];
    return { input, weight, product: input * weight };
  });
  const sum = terms.reduce((a, t) => a + t.product, 0);
  const bias = b[index];
  return { terms, sum, bias, result: check(sum + bias, y[position * outputs + index]) };
}

/** One hidden neuron: block0.ln2 times a column of w1 plus b1, then GELU. */
export function explainNeuron(
  trace: readonly NamedTensor[],
  weights: readonly NamedTensor[],
  dModel: number,
  hidden: number,
  position: number,
  neuron: number,
): FfnNeuron | null {
  const names = { input: 'block0.ln2', w: 'block0.ffn.w1', b: 'block0.ffn.b1', result: 'block0.ffn.pre' };
  const sum = weightedSum(trace, weights, names, dModel, hidden, position, neuron);
  const act = trace.find((t) => t.name === 'block0.ffn.act')?.values[position * hidden + neuron];
  if (!sum || act === undefined) return null;
  return { ...sum, gelu: check(gelu(sum.result.traced), act) };
}

/** One output dimension: block0.ffn.act times a column of w2 plus b2. */
export function explainOutput(
  trace: readonly NamedTensor[],
  weights: readonly NamedTensor[],
  dModel: number,
  hidden: number,
  position: number,
  dimension: number,
): FfnSum | null {
  const names = { input: 'block0.ffn.act', w: 'block0.ffn.w2', b: 'block0.ffn.b2', result: 'block0.ffn.out' };
  return weightedSum(trace, weights, names, hidden, dModel, position, dimension);
}
