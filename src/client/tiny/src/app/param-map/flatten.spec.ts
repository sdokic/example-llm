import { flattenWeights } from './flatten';

describe('flattenWeights', () => {
  it('concatenates the values in order with the offset of each tensor', () => {
    const flat = flattenWeights([
      { name: 'a', shape: [2, 2], values: [1, 2, 3, 4] },
      { name: 'b', shape: [2], values: [5, 6] },
    ]);
    expect(flat.tensors.map((t) => [t.name, t.offset])).toEqual([
      ['a', 0],
      ['b', 4],
    ]);
    expect([...flat.values]).toEqual([1, 2, 3, 4, 5, 6]);
  });

  it('gives an empty array for no tensors', () => {
    expect(flattenWeights([]).values.length).toBe(0);
  });
});
