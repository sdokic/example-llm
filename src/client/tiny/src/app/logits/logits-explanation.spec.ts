import { NamedTensor } from '../api/models';
import { LAYER_NORM_EPSILON, explainFinalNorm, explainLayerNorm, explainLogit, topRanks } from './logits-explanation';

// dModel 2, vocabulary 4, 2 positions. Non-trivial gain and bias, non-square non-symmetric tok_emb.
const t = (name: string, values: number[]): NamedTensor => ({ name, shape: [values.length], values });
// Position 1: x = [1, 5], mean 3, variance 4.
const n = 2 / Math.sqrt(4 + LAYER_NORM_EPSILON);
const lnF = [0, 0, -n * 2 + 1, n * 3 - 1];
const table = [1, 2, 3, 4, 5, 6, 7, 8];
const logits = [0, 1].flatMap((p) => [0, 1, 2, 3].map((c) => lnF[p * 2] * table[c * 2] + lnF[p * 2 + 1] * table[c * 2 + 1]));
export const TRACE = [t('block0.resid2', [7, 7, 1, 5]), t('ln_f', lnF), t('logits', logits)];
export const LOGIT_WEIGHTS = [t('ln_f.gain', [2, 3]), t('ln_f.bias', [1, -1]), t('tok_emb', table)];

describe('final norm and logits explanation', () => {
  it('normalizes with the mean, the population variance, gain and bias', () => {
    const e = explainFinalNorm(TRACE, LOGIT_WEIGHTS, 2, 1, 0)!;
    expect([e.mean, e.variance, e.centered, e.gain, e.bias]).toEqual([3, 4, -2, 2, 1]);
    expect(e.result.computed).toBeCloseTo(-1, 4);
    expect(e.result.matches).toBeTrue();
  });

  it('handles a constant vector without dividing by zero', () => {
    const e = explainFinalNorm(TRACE, LOGIT_WEIGHTS, 2, 0, 1)!;
    expect(e.variance).toBe(0);
    expect(e.normalized).toBe(0);
    expect(e.result.computed).toBe(-1);
    expect(e.result.matches).toBeFalse();
  });

  it('builds a logit from ln_f and the row of the character', () => {
    const e = explainLogit(TRACE, LOGIT_WEIGHTS, 2, 4, 1, 1)!;
    expect(e.terms.map((x) => x.weight)).toEqual([3, 4]);
    expect(e.result.matches).toBeTrue();
  });

  it('returns null for missing data or a selection that does not exist', () => {
    expect(explainFinalNorm(TRACE, [], 2, 1, 0)).toBeNull();
    expect(explainFinalNorm(TRACE, LOGIT_WEIGHTS, 2, 2, 0)).toBeNull();
    expect(explainFinalNorm(TRACE, LOGIT_WEIGHTS, 2, 1, 2)).toBeNull();
    expect(explainLogit(TRACE, [], 2, 4, 1, 0)).toBeNull();
    expect(explainLogit(TRACE, LOGIT_WEIGHTS, 2, 4, 1, 4)).toBeNull();
  });

  it('reads the input, output, gain and bias of the named LayerNorm', () => {
    const rename = (list: NamedTensor[]) =>
      list.map((x) => ({ ...x, name: x.name.replace('block0.resid2', 'embedding_sum').replace('ln_f', 'block0.ln1') }));
    const e = explainLayerNorm(rename(TRACE), rename(LOGIT_WEIGHTS), 'embedding_sum', 'block0.ln1', 2, 1, 0)!;
    expect([e.mean, e.variance, e.gain, e.bias]).toEqual([3, 4, 2, 1]);
    expect(e.result.matches).toBeTrue();
  });

  it('ranks the highest values', () => {
    expect([...topRanks([1, 9, 3, 7])]).toEqual([[1, 1], [3, 2], [2, 3]]);
  });
});
