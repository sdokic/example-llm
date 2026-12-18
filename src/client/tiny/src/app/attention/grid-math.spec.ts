import { STEP, cellText, rowSummary, cellX, cellY, gridHeight, gridWidth, isMasked, moveCell } from './grid-math';

describe('attention grid math', () => {
  it('masks the future and nothing else', () => {
    expect(isMasked(0, 1)).toBeTrue();
    expect(isMasked(2, 5)).toBeTrue();
    expect(isMasked(1, 1)).toBeFalse(); // itself
    expect(isMasked(3, 0)).toBeFalse(); // the past
  });

  it('places cells on a regular grid inside the size', () => {
    expect(cellX(1) - cellX(0)).toBe(STEP);
    expect(cellY(2) - cellY(1)).toBe(STEP);
    expect(gridWidth(4)).toBeGreaterThan(cellX(3));
    expect(gridHeight(4)).toBeGreaterThan(cellY(3));
  });

  describe('moveCell', () => {
    it('moves between visible cells', () => {
      expect(moveCell(2, 1, 'ArrowRight', 4)).toEqual({ row: 2, col: 2 });
      expect(moveCell(2, 1, 'ArrowLeft', 4)).toEqual({ row: 2, col: 0 });
      expect(moveCell(2, 1, 'ArrowDown', 4)).toEqual({ row: 3, col: 1 });
      expect(moveCell(2, 1, 'ArrowUp', 4)).toEqual({ row: 1, col: 1 });
    });

    it('never moves into a masked cell', () => {
      expect(moveCell(1, 1, 'ArrowRight', 4)).toEqual({ row: 1, col: 1 });
      expect(moveCell(1, 1, 'ArrowUp', 4)).toEqual({ row: 1, col: 1 }); // (0,1) is masked
    });

    it('stays inside the grid', () => {
      expect(moveCell(0, 0, 'ArrowLeft', 4)).toEqual({ row: 0, col: 0 });
      expect(moveCell(0, 0, 'ArrowUp', 4)).toEqual({ row: 0, col: 0 });
      expect(moveCell(3, 0, 'ArrowDown', 4)).toEqual({ row: 3, col: 0 });
    });

    it('jumps to the first and last visible cell of the row, and ignores other keys', () => {
      expect(moveCell(3, 1, 'Home', 4)).toEqual({ row: 3, col: 0 });
      expect(moveCell(3, 1, 'End', 4)).toEqual({ row: 3, col: 3 });
      expect(moveCell(3, 1, 'x', 4)).toEqual({ row: 3, col: 1 });
    });
  });

  it('describes a cell with both characters, both positions and the value rounded to 3 decimals', () => {
    const text = cellText('weights', 'h', 3, 'e', 1, 0.123456789);
    expect(text).not.toContain('Head');
    for (const part of ["'h'", 'position 3', "'e'", 'position 1', '0.123', 'weight']) {
      expect(text).toContain(part);
    }
    expect(text).not.toContain('0.1234');
  });

  it('states the sign of a score in words and rounds it', () => {
    expect(cellText('scores', 'a', 0, 'a', 0, -1.5)).toContain('-1.500 (negative)');
    expect(cellText('scores', 'a', 0, 'a', 0, 2.25)).toContain('2.250 (positive)');
    expect(cellText('scores', 'a', 0, 'a', 0, 0)).toContain('0.000 (zero)');
  });

  describe('rowSummary', () => {
    const labels = ['a', 'b', 'c'];
    const values = [1, 0, 0, 0.25, 0.75, 0, 0.1, 0.5, 0.4]; // 3 x 3

    it('names the strongest key of the selected row', () => {
      expect(rowSummary('weights', labels, values, 3, 2)).toBe(
        "Reading 'c' (position 2): strongest at 'b' (position 1), 0.500.",
      );
    });

    it('says the first row can only look at itself', () => {
      expect(rowSummary('weights', labels, values, 3, 0)).toContain('can only look at itself');
    });

    it('ignores masked cells', () => {
      const v = [1, 9, 9, 0.2, 0.8, 9, 0.1, 0.2, 0.7];
      expect(rowSummary('weights', labels, v, 3, 1)).toContain("'b' (position 1)");
    });

    it('gives the highest and lowest score', () => {
      const v = [1, 0, 0, -2, 3, 0, 0.5, -4, 1];
      expect(rowSummary('scores', labels, v, 3, 2)).toBe(
        "Reading 'c' (position 2): highest score at 'c' (position 2), 1.000, lowest at 'b' (position 1), -4.000.",
      );
    });

    it('returns nothing for a row outside the grid', () => {
      expect(rowSummary('weights', labels, values, 3, 5)).toBe('');
    });
  });
});
