import { FORWARD, VOCAB } from '../testing/fixtures';
import { compareRows, probabilityRow, signed, topToken } from './compare';

describe('compare helpers', () => {
  it('pairs the rows by token, largest baseline first, with modified minus baseline', () => {
    const rows = compareRows([0.1, 0.5, 0.4], [0.2, 0.3, 0.5], ['a', 'b', 'c']);
    expect(rows.map((r) => r.label)).toEqual(['b', 'c', 'a']);
    expect(rows[0]).toEqual(jasmine.objectContaining({ baseline: 0.5, modified: 0.3 }));
    expect(rows[0].difference).toBeCloseTo(-0.2, 6);
    expect(rows[2].difference).toBeCloseTo(0.1, 6);
  });

  it('keeps the exact server values next to the difference', () => {
    const rows = compareRows([0.123456789], [0.987654321], ['a']);
    expect(rows[0].baseline).toBe(0.123456789);
    expect(rows[0].modified).toBe(0.987654321);
  });

  it('finds the top token of a row', () => {
    expect(topToken([0.1, 0.6, 0.3], ['a', 'b', 'c'])).toBe('b');
    expect(topToken([0.5, 0.5], ['a', 'b'])).toBe('a'); // first wins a tie
  });

  it('shows a space as a visible symbol', () => {
    expect(topToken([0.1, 0.9], ['a', ' '])).not.toBe(' ');
  });

  it('formats a signed difference', () => {
    expect(signed(0.0123)).toBe('+0.0123');
    expect(signed(-0.0123)).toBe('−0.0123');
    expect(signed(0)).toBe('0.0000');
  });

  it('reads the probabilities of one position from a response', () => {
    expect(probabilityRow(FORWARD, 0, VOCAB.length)).toEqual([0.1, 0.2, 0.3, 0.4]);
    expect(probabilityRow(FORWARD, 1, VOCAB.length)).toEqual([0.4, 0.3, 0.2, 0.1]);
    expect(probabilityRow(FORWARD, 5, VOCAB.length)).toBeNull(); // no such position
  });
});
