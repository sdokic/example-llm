/** Tolerance for the check between the recomputed value and the trace value (values are shown with 3 decimals). */
export const CHECK_TOLERANCE = 1e-3;

export interface ScoreTerm {
  readonly q: number;
  readonly k: number;
  readonly product: number;
}

export interface SoftmaxStep {
  /** Visible scores of the row (positions 0..row), the only ones that take part. */
  readonly scores: readonly number[];
  readonly max: number;
  /** exp(score - max) for each visible score. */
  readonly exps: readonly number[];
  readonly sum: number;
  /** exp(selected - max) / sum, computed here only to show the steps. */
  readonly weight: number;
  /** The weight the model reported for this cell. */
  readonly traceWeight: number;
  readonly matches: boolean;
}

export interface ScoreExplanation {
  readonly head: number;
  readonly row: number;
  readonly col: number;
  /** True when col > row: the model may not look at later positions. */
  readonly masked: boolean;
  readonly terms: readonly ScoreTerm[];
  readonly dot: number;
  readonly headSize: number;
  /** sqrt(headSize), the divisor. */
  readonly divisor: number;
  readonly scaled: number;
  /** The score the model reported (the number in the table). */
  readonly traceScore: number;
  readonly difference: number;
  readonly matches: boolean;
  readonly softmax: SoftmaxStep | null;
}

export interface ExplainInput {
  readonly head: number;
  readonly row: number;
  readonly col: number;
  /** Row-major [n][headSize] query vectors of this head, from the trace. */
  readonly q: readonly number[];
  /** Row-major [n][headSize] key vectors of this head, from the trace. */
  readonly k: readonly number[];
  readonly headSize: number;
  readonly size: number;
  /** Row-major [n][n] scaled scores of this head, from the trace. */
  readonly scores: readonly number[];
  /** Row-major [n][n] weights of this head, from the trace (optional). */
  readonly weights?: readonly number[] | null;
}

/**
 * Builds the step-by-step explanation of one score. The model's own score is never replaced: the products,
 * sum and division are recomputed only to be shown and checked against it.
 * Returns null when the cell does not exist or the trace lacks the values.
 */
export function explainScore(input: ExplainInput): ScoreExplanation | null {
  const { head, row, col, q, k, headSize, size, scores, weights } = input;
  if (row < 0 || col < 0 || row >= size || col >= size || headSize < 1) return null;
  if (q.length < size * headSize || k.length < size * headSize || scores.length < size * size) return null;
  const divisor = Math.sqrt(headSize);
  const masked = col > row;
  const traceScore = scores[row * size + col];
  if (masked) {
    return {
      head, row, col, masked, terms: [], dot: 0, headSize, divisor, scaled: 0, traceScore,
      difference: 0, matches: true, softmax: null,
    };
  }
  const terms: ScoreTerm[] = [];
  let dot = 0;
  for (let i = 0; i < headSize; i++) {
    const qi = q[row * headSize + i];
    const ki = k[col * headSize + i];
    terms.push({ q: qi, k: ki, product: qi * ki });
    dot += qi * ki;
  }
  const scaled = dot / divisor;
  const difference = Math.abs(scaled - traceScore);
  return {
    head, row, col, masked, terms, dot, headSize, divisor, scaled, traceScore, difference,
    matches: difference <= CHECK_TOLERANCE,
    softmax: softmaxStep(scores, weights ?? null, size, row, col),
  };
}

function softmaxStep(
  scores: readonly number[],
  weights: readonly number[] | null,
  size: number,
  row: number,
  col: number,
): SoftmaxStep | null {
  if (!weights || weights.length < size * size) return null;
  const visible = scores.slice(row * size, row * size + row + 1);
  const max = Math.max(...visible);
  const exps = visible.map((s) => Math.exp(s - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  const weight = exps[col] / sum;
  const traceWeight = weights[row * size + col];
  return {
    scores: visible, max, exps, sum, weight, traceWeight,
    matches: Math.abs(weight - traceWeight) <= CHECK_TOLERANCE,
  };
}

/** Three decimals with a real minus sign, as in the table. */
export function fmt(value: number): string {
  return value.toFixed(3).replace('-', '−');
}

/** Three decimals without trailing zeros (for the divisor: 2, not 2.000). */
export function fmtShort(value: number): string {
  return fmt(value).replace(/\.?0+$/, '');
}
