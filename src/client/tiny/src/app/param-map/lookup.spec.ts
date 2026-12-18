import { exactValue, filterNames, pageCount, pageOf, pageRange, parseLocalIndex, rowCol } from './lookup';

describe('lookup helpers', () => {
  it('formats float32 values so they read back exactly, keeping the sign', () => {
    for (const v of [0.1, -0.2, 1e-7, 123456.78, 0, 3]) {
      const f = Math.fround(v);
      expect(Math.fround(Number(exactValue(f)))).toBe(f);
    }
    expect(exactValue(Math.fround(0.1))).toBe('0.1');
    expect(exactValue(Math.fround(-0.25))).toBe('-0.25');
  });

  it('filters names without regard to case, and blank keeps all', () => {
    const names = ['tok_emb', 'blocks.0.attn.wq', 'ln_f.gain'];
    expect(filterNames(names, 'ATTN')).toEqual(['blocks.0.attn.wq']);
    expect(filterNames(names, '  ')).toEqual(names);
    expect(filterNames(names, 'zzz')).toEqual([]);
  });

  it('validates a local index', () => {
    expect(parseLocalIndex('0', 5)).toEqual({ ok: true, index: 0 });
    expect(parseLocalIndex(' 4 ', 5)).toEqual({ ok: true, index: 4 });
    for (const bad of ['', '  ', '5', '-1', '1.5', 'abc', '1e2']) {
      expect(parseLocalIndex(bad, 5).ok).withContext(bad).toBeFalse();
    }
    expect(parseLocalIndex('0', 0).ok).toBeFalse();
  });

  it('pages cover every value, 50 at a time', () => {
    expect(pageCount(0)).toBe(1);
    expect(pageCount(50)).toBe(1);
    expect(pageCount(51)).toBe(2);
    expect(pageRange(120, 2)).toEqual({ start: 100, end: 120 });
    expect(pageRange(120, 9)).toEqual({ start: 100, end: 120 });
    expect(pageRange(0, 0)).toEqual({ start: 0, end: 0 });
    expect(pageOf(49)).toBe(0);
    expect(pageOf(50)).toBe(1);
  });

  it('derives row and column from the displayed matrix', () => {
    expect(rowCol([4, 2], 5)).toEqual({ row: 2, col: 1 });
    expect(rowCol([8], 3)).toEqual({ row: 0, col: 3 });
    expect(rowCol([2, 3, 4], 13)).toEqual({ row: 1, col: 1 });
  });
});
