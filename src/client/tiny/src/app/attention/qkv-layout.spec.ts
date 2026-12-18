import { headGroups, headOfColumn, maxAbs, tintStrength } from './qkv-layout';

describe('qkv-layout', () => {
  it('groups columns by head from the config', () => {
    expect(headGroups(8, 4)).toEqual([
      { head: 0, start: 0, span: 4 },
      { head: 1, start: 4, span: 4 },
    ]);
    expect(headGroups(6, 4).map((g) => g.span)).toEqual([4, 2]);
    expect(headGroups(0, 4)).toEqual([]);
  });
  it('maps a column to its head', () => {
    expect([0, 3, 4, 7].map((c) => headOfColumn(c, 4))).toEqual([0, 0, 1, 1]);
  });
  it('scales the tint by absolute value', () => {
    expect(tintStrength(-2, 4)).toBe(0.5);
    expect(tintStrength(9, 4)).toBe(1);
    expect(tintStrength(1, 0)).toBe(0);
    expect(maxAbs([1, -5, 3])).toBe(5);
  });
});
