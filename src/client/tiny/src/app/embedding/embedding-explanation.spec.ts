import { NamedTensor } from '../api/models';
import { explainEmbedding } from './embedding-explanation';

// Hand-made values, not real model output. dModel 2, tokens 0 and 2 at positions 0 and 1.
const WEIGHTS: NamedTensor[] = [
  { name: 'tok_emb', shape: [3, 2], values: [1, 2, 3, 4, 5, 6] },
  { name: 'pos_emb', shape: [2, 2], values: [10, 20, 30, 40] },
];
const TRACE: NamedTensor[] = [{ name: 'embedding_sum', shape: [2, 2], values: [11, 22, 35, 46] }];

describe('explainEmbedding', () => {
  it('adds the token row and the position row', () => {
    const e = explainEmbedding(TRACE, WEIGHTS, 2, 2, 1, 1)!;
    expect([e.token, e.place, e.result.computed, e.result.traced]).toEqual([6, 40, 46, 46]);
    expect(e.result.matches).toBeTrue();
  });

  it('reports a mismatch', () => {
    expect(explainEmbedding(TRACE, WEIGHTS, 2, 1, 1, 1)!.result.matches).toBeFalse();
  });

  it('returns null for missing data or a bad index', () => {
    expect(explainEmbedding([], WEIGHTS, 2, 0, 0, 0)).toBeNull();
    expect(explainEmbedding(TRACE, [], 2, 0, 0, 0)).toBeNull();
    expect(explainEmbedding(TRACE, WEIGHTS, 2, 0, 0, 2)).toBeNull();
    expect(explainEmbedding(TRACE, WEIGHTS, 2, 9, 0, 0)).toBeNull();
  });
});
