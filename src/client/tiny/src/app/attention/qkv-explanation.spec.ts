import { explainQkv } from './qkv-explanation';

describe('explainQkv', () => {
  const t = (name: string, values: number[]) => ({ name, shape: [2, 2], values });
  // Z row 1 = [3, 4]. W = [[1, 2], [5, 7]] is not symmetric, so swapped rows and columns would show.
  const trace = [
    t('block0.ln1', [9, 9, 3, 4]),
    t('block0.attn.q', [0, 0, 23, 34]),
    t('block0.attn.k', [0, 0, 6, 8]),
    t('block0.attn.v', [0, 0, 4, 3]),
  ];
  const weights = [
    t('block0.attn.wq', [1, 2, 5, 7]),
    t('block0.attn.wk', [2, 0, 0, 2]),
    t('block0.attn.wv', [0, 1, 1, 0]),
  ];

  it('multiplies the row of Z by the column of the weight matrix', () => {
    const e = explainQkv(trace, weights, 'q', 2, 1, 0)!;
    expect(e.terms.map((x) => [x.z, x.w, x.product])).toEqual([[3, 1, 3], [4, 5, 20]]);
    expect([e.sum, e.traced, e.matches]).toEqual([23, 23, true]);
    expect(explainQkv(trace, weights, 'q', 2, 1, 1)!.sum).toBe(34);
  });

  it('uses the matching weights for K and V', () => {
    expect(explainQkv(trace, weights, 'k', 2, 1, 1)!.sum).toBe(8);
    expect(explainQkv(trace, weights, 'v', 2, 1, 0)!.sum).toBe(4);
  });

  it('reports a mismatch', () => {
    expect(explainQkv(trace, weights, 'q', 2, 0, 0)!.matches).toBeFalse();
  });

  it('returns null for missing values or a position that does not exist', () => {
    expect(explainQkv(trace, [], 'q', 2, 1, 0)).toBeNull();
    expect(explainQkv(trace.slice(1), weights, 'q', 2, 1, 0)).toBeNull();
    expect(explainQkv(trace, weights, 'q', 2, 2, 0)).toBeNull();
  });
});
