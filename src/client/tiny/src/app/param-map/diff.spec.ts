import { differenceOf, layoutMismatch, tensorSummary } from './diff';
import { flattenWeights } from './flatten';

const make = (a: number[], b: number[], name = 'b') =>
  flattenWeights([
    { name: 'a', shape: [2, 2], values: a },
    { name, shape: [2], values: b },
  ]);

describe('differenceOf', () => {
  it('is later minus earlier per parameter', () => {
    const d = differenceOf(make([1, 2, 3, 4], [0, 0]), make([1.5, 2, 2, 4], [0, 0.25]));
    expect('error' in d).toBeFalse();
    if ('error' in d) return;
    expect(Array.from(d.values)).toEqual([0.5, 0, -1, 0, 0, 0.25]);
    expect(d.max).toBe(1);
  });

  it('gives all zeros and max 0 for equal states', () => {
    const d = differenceOf(make([1, 2, 3, 4], [5, 6]), make([1, 2, 3, 4], [5, 6]));
    if ('error' in d) return fail(d.error);
    expect(Array.from(d.values).every((v) => v === 0)).toBeTrue();
    expect(d.max).toBe(0);
  });

  it('refuses a name, order or shape mismatch with a reason and no values', () => {
    const base = make([1, 2, 3, 4], [5, 6]);
    expect(differenceOf(base, make([1, 2, 3, 4], [5, 6], 'c'))).toEqual(jasmine.objectContaining({ error: jasmine.any(String) }));
    const reshaped = flattenWeights([
      { name: 'a', shape: [4], values: [1, 2, 3, 4] },
      { name: 'b', shape: [2], values: [5, 6] },
    ]);
    const r = differenceOf(base, reshaped);
    expect('values' in r).toBeFalse();
    expect(layoutMismatch(base, reshaped)).toContain('shape');
    const fewer = flattenWeights([{ name: 'a', shape: [2, 2], values: [1, 2, 3, 4] }]);
    expect('error' in differenceOf(base, fewer)).toBeTrue();
  });
});

describe('tensorSummary', () => {
  it('reports count, mean and largest with its local index, sorted by largest change', () => {
    const earlier = make([0, 0, 0, 0], [0, 0]);
    const later = make([0.1, -0.3, 0, 0.1], [0.5, 0.5]);
    const d = differenceOf(earlier, later);
    if ('error' in d) return fail(d.error);
    const rows = tensorSummary(later.tensors, d.values);
    expect(rows.map((r) => r.name)).toEqual(['b', 'a']);
    expect(rows[0].count).toBe(2);
    expect(rows[0].mean).toBeCloseTo(0.5, 6);
    expect(rows[0].largestIndex).toBe(0); // tie: lower index
    expect(rows[1].count).toBe(4);
    expect(rows[1].mean).toBeCloseTo(0.125, 6);
    expect(rows[1].largest).toBeCloseTo(0.3, 6);
    expect(rows[1].largestIndex).toBe(1);
  });

  it('keeps unchanged tensors, as zero, in their original order', () => {
    const s = make([1, 1, 1, 1], [1, 1]);
    const d = differenceOf(s, s);
    if ('error' in d) return fail(d.error);
    const rows = tensorSummary(s.tensors, d.values);
    expect(rows.map((r) => r.name)).toEqual(['a', 'b']);
    expect(rows.every((r) => r.mean === 0 && r.largest === 0)).toBeTrue();
  });
});
