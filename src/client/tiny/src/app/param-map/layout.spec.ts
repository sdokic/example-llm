import { STEP, cellForIndex, dims, hitTest, layoutBlocks, moveFocus } from './layout';

const tensors = [
  { name: 'a', shape: [3, 4], offset: 0 },
  { name: 'b', shape: [5], offset: 12 },
  { name: 'c', shape: [2, 2], offset: 17 },
];
const total = 21;

describe('param map layout', () => {
  it('treats 1-D tensors as one row', () => {
    expect(dims([5])).toEqual({ rows: 1, cols: 5 });
    expect(dims([3, 4])).toEqual({ rows: 3, cols: 4 });
  });

  it('gives every parameter exactly one cell', () => {
    const { blocks } = layoutBlocks(tensors, 1000);
    expect(blocks.reduce((n, b) => n + b.rows * b.cols, 0)).toBe(total);
  });

  it('wraps blocks onto a new shelf when the width is small', () => {
    const wide = layoutBlocks(tensors, 1000);
    const narrow = layoutBlocks(tensors, 120);
    expect(new Set(wide.blocks.map((b) => b.y)).size).toBe(1);
    expect(new Set(narrow.blocks.map((b) => b.y)).size).toBeGreaterThan(1);
    expect(narrow.height).toBeGreaterThan(wide.height);
  });

  it('hit-tests a cell and ignores gaps and empty space', () => {
    const { blocks } = layoutBlocks(tensors, 1000);
    const a = blocks[0];
    const hit = hitTest(blocks, a.x + 2 * STEP + 3, a.gridY + 1 * STEP + 3);
    expect(hit?.block.name).toBe('a');
    expect(hit?.row).toBe(1);
    expect(hit?.col).toBe(2);
    expect(hit?.index).toBe(1 * 4 + 2);
    expect(hitTest(blocks, a.x + 12.5, a.gridY + 3)).toBeNull(); // in the gap
    expect(hitTest(blocks, 5000, 5000)).toBeNull();
  });

  it('maps a flat index back to its tensor', () => {
    const { blocks } = layoutBlocks(tensors, 1000);
    expect(cellForIndex(blocks, 13)?.block.name).toBe('b');
    expect(cellForIndex(blocks, 18)).toEqual(jasmine.objectContaining({ row: 0, col: 1 }));
    expect(cellForIndex(blocks, total)).toBeNull();
  });

  it('moves focus with the arrow keys and stays in range', () => {
    const { blocks } = layoutBlocks(tensors, 1000);
    expect(moveFocus(blocks, 5, 'ArrowRight', total)).toBe(6);
    expect(moveFocus(blocks, 5, 'ArrowDown', total)).toBe(9);
    expect(moveFocus(blocks, 9, 'ArrowDown', total)).toBe(9); // index 9 is already in the last row of 'a'
    expect(moveFocus(blocks, 0, 'ArrowLeft', total)).toBe(0);
    expect(moveFocus(blocks, 0, 'ArrowUp', total)).toBe(0);
    expect(moveFocus(blocks, 3, 'End', total)).toBe(total - 1);
  });
});
