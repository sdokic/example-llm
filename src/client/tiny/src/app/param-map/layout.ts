/** Pure layout and hit-testing for the parameter map. One cell per parameter. */

export interface MapTensor {
  readonly name: string;
  readonly shape: readonly number[];
  /** Index of the tensor's first value in the flat value array. */
  readonly offset: number;
}

export interface Block {
  readonly name: string;
  readonly offset: number;
  readonly rows: number;
  readonly cols: number;
  /** Top-left of the label. */
  readonly x: number;
  readonly y: number;
  /** Top of the cell grid (below the label). */
  readonly gridY: number;
  readonly width: number;
}

export interface Layout {
  readonly blocks: readonly Block[];
  readonly height: number;
}

export interface CellRef {
  readonly block: Block;
  readonly row: number;
  readonly col: number;
  /** Index in the flat value array. */
  readonly index: number;
}

export const CELL = 12;
export const GAP = 2;
export const STEP = CELL + GAP;
export const LABEL_HEIGHT = 14;
export const BLOCK_GAP = 14;
const LABEL_CHAR_WIDTH = 6.2;

export function dims(shape: readonly number[]): { rows: number; cols: number } {
  if (shape.length === 0) return { rows: 1, cols: 1 };
  if (shape.length === 1) return { rows: 1, cols: shape[0] };
  return { rows: shape[0], cols: shape.slice(1).reduce((a, b) => a * b, 1) };
}

/** Packs the tensors left to right, wrapping when a block would pass maxWidth. */
export function layoutBlocks(tensors: readonly MapTensor[], maxWidth: number): Layout {
  const blocks: Block[] = [];
  let x = 0;
  let y = 0;
  let shelfHeight = 0;
  for (const t of tensors) {
    const { rows, cols } = dims(t.shape);
    const width = Math.max(cols * STEP - GAP, Math.ceil(t.name.length * LABEL_CHAR_WIDTH));
    const height = LABEL_HEIGHT + rows * STEP - GAP;
    if (x > 0 && x + width > maxWidth) {
      x = 0;
      y += shelfHeight + BLOCK_GAP;
      shelfHeight = 0;
    }
    blocks.push({ name: t.name, offset: t.offset, rows, cols, x, y, gridY: y + LABEL_HEIGHT, width });
    x += width + BLOCK_GAP;
    shelfHeight = Math.max(shelfHeight, height);
  }
  return { blocks, height: y + shelfHeight };
}

export function cellRect(block: Block, row: number, col: number): { x: number; y: number } {
  return { x: block.x + col * STEP, y: block.gridY + row * STEP };
}

export function hitTest(blocks: readonly Block[], px: number, py: number): CellRef | null {
  for (const block of blocks) {
    const col = Math.floor((px - block.x) / STEP);
    const row = Math.floor((py - block.gridY) / STEP);
    if (col < 0 || row < 0 || col >= block.cols || row >= block.rows) continue;
    // Ignore the gap between cells.
    if ((px - block.x) % STEP >= CELL || (py - block.gridY) % STEP >= CELL) continue;
    return { block, row, col, index: block.offset + row * block.cols + col };
  }
  return null;
}

export function cellForIndex(blocks: readonly Block[], index: number): CellRef | null {
  for (const block of blocks) {
    const local = index - block.offset;
    if (local >= 0 && local < block.rows * block.cols) {
      return { block, row: Math.floor(local / block.cols), col: local % block.cols, index };
    }
  }
  return null;
}

/** Keyboard navigation. Left/right step through values; up/down move a row inside a tensor. */
export function moveFocus(blocks: readonly Block[], index: number, key: string, total: number): number {
  const cell = cellForIndex(blocks, index);
  switch (key) {
    case 'ArrowRight':
      return Math.min(total - 1, index + 1);
    case 'ArrowLeft':
      return Math.max(0, index - 1);
    case 'ArrowDown':
      return cell && cell.row + 1 < cell.block.rows ? index + cell.block.cols : index;
    case 'ArrowUp':
      return cell && cell.row > 0 ? index - cell.block.cols : index;
    case 'Home':
      return 0;
    case 'End':
      return total - 1;
    default:
      return index;
  }
}
