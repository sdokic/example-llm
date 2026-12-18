import { NamedTensor } from '../api/models';
import { QkvKind } from './qkv-layout';
import { CHECK_TOLERANCE } from './score-explanation';

export interface QkvTerm {
  readonly z: number;
  readonly w: number;
  readonly product: number;
}

export interface QkvExplanation {
  readonly terms: readonly QkvTerm[];
  readonly sum: number;
  /** The number the model reported (the one in the table). */
  readonly traced: number;
  readonly matches: boolean;
}

/**
 * How one number of Q, K or V was made: result[row][col] = sum over i of Z[row][i] * W[i][col], with Z the traced
 * block0.ln1 and no bias. The traced result stays authoritative. Returns null when a value is missing.
 */
export function explainQkv(
  trace: readonly NamedTensor[],
  weights: readonly NamedTensor[],
  kind: QkvKind,
  dModel: number,
  row: number,
  col: number,
): QkvExplanation | null {
  const z = trace.find((t) => t.name === 'block0.ln1')?.values;
  const result = trace.find((t) => t.name === `block0.attn.${kind}`)?.values;
  const w = weights.find((t) => t.name === `block0.attn.w${kind}`)?.values;
  if (!z || !result || !w || row < 0 || col < 0 || col >= dModel) return null;
  const end = (row + 1) * dModel;
  if (z.length < end || result.length < end || w.length < dModel * dModel) return null;
  const terms = Array.from({ length: dModel }, (_, i) => {
    const zi = z[row * dModel + i];
    const wi = w[i * dModel + col];
    return { z: zi, w: wi, product: zi * wi };
  });
  const sum = terms.reduce((a, t) => a + t.product, 0);
  const traced = result[row * dModel + col];
  return { terms, sum, traced, matches: Math.abs(sum - traced) <= CHECK_TOLERANCE };
}
