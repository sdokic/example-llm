import { NamedTensor } from '../api/models';
import { CHECK_TOLERANCE } from '../attention/score-explanation';
import { Checked } from '../ffn/ffn-explanation';
import { positionRow } from '../logits/logits-explanation';

export interface SoftmaxTerm {
  readonly logit: number;
  /** exp(logit - largest logit) */
  readonly exponential: number;
  readonly probability: number;
}

export interface Softmax {
  /** One entry per token of the vocabulary. */
  readonly terms: readonly SoftmaxTerm[];
  readonly largest: number;
  /** The sum of all exponentials. */
  readonly sum: number;
  /** The sum of all traced probabilities. */
  readonly total: number;
  readonly result: Checked;
}

/**
 * probabilities[c] = exp(logits[c] - largest) / sum of the same over all tokens. Like TensorOps.Softmax, the
 * largest logit is subtracted first. The listed probabilities are the traced ones.
 */
export function explainSoftmax(
  trace: readonly NamedTensor[],
  vocabSize: number,
  position: number,
  token: number,
): Softmax | null {
  const logits = positionRow(trace, 'logits', vocabSize, position);
  const probabilities = positionRow(trace, 'probabilities', vocabSize, position);
  if (!logits || !probabilities || token < 0 || token >= vocabSize) return null;
  const largest = Math.max(...logits);
  const exponentials = logits.map((l) => Math.exp(l - largest));
  const sum = exponentials.reduce((a, v) => a + v, 0);
  const computed = exponentials[token] / sum;
  const traced = probabilities[token];
  return {
    terms: logits.map((logit, i) => ({ logit, exponential: exponentials[i], probability: probabilities[i] })),
    largest,
    sum,
    total: probabilities.reduce((a, v) => a + v, 0),
    result: { computed, traced, matches: Math.abs(computed - traced) <= CHECK_TOLERANCE },
  };
}
