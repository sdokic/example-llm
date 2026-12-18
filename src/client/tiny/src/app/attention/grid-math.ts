/** Pure helpers for the attention heatmaps. Geometry, masking, navigation and text only. */

export type AttentionMode = 'weights' | 'scores';

export const CELL = 32;
export const GAP = 3;
export const STEP = CELL + GAP;
/** Space on the left for row labels and on the top for column labels. */
export const MARGIN_LEFT = 40;
export const MARGIN_TOP = 34;

export function gridWidth(size: number): number {
  return MARGIN_LEFT + size * STEP;
}

export function gridHeight(size: number): number {
  return MARGIN_TOP + size * STEP;
}

export function cellX(col: number): number {
  return MARGIN_LEFT + col * STEP;
}

export function cellY(row: number): number {
  return MARGIN_TOP + row * STEP;
}

/** Causal mask: a position cannot look at positions after itself. */
export function isMasked(row: number, col: number): boolean {
  return col > row;
}

/**
 * Next cell for an arrow key. Moves stay on visible (unmasked) cells and inside the grid;
 * a move that is not possible returns the same cell.
 */
export function moveCell(
  row: number,
  col: number,
  key: string,
  size: number,
): { row: number; col: number } {
  let r = row;
  let c = col;
  switch (key) {
    case 'ArrowRight':
      c = col + 1;
      break;
    case 'ArrowLeft':
      c = col - 1;
      break;
    case 'ArrowDown':
      r = row + 1;
      break;
    case 'ArrowUp':
      r = row - 1;
      break;
    case 'Home':
      c = 0;
      break;
    case 'End':
      c = row;
      break;
    default:
      return { row, col };
  }
  if (r < 0 || c < 0 || r >= size || c >= size || isMasked(r, c)) return { row, col };
  return { row: r, col: c };
}

/** Display format for a cell value: 3 decimals, like the table view. */
function fmt(value: number): string {
  return value.toFixed(3);
}

/** Text for a tooltip and screen readers. Values are rounded to 3 decimals (the table view shows the same). */
export function cellText(
  mode: AttentionMode,
  queryChar: string,
  row: number,
  keyChar: string,
  col: number,
  value: number,
): string {
  const where = `Reading '${queryChar}' (position ${row}), looking at '${keyChar}' (position ${col}).`;
  if (mode === 'weights') return `${where} Attention weight ${fmt(value)}`;
  const sign = value < 0 ? 'negative' : value > 0 ? 'positive' : 'zero';
  return `${where} Scaled score ${fmt(value)} (${sign})`;
}

/**
 * One sentence about the selected reading position of a head, so the strongest key can be read without walking every cell.
 * It only picks a maximum (and for scores a minimum) of values the API sent.
 */
export function rowSummary(
  mode: AttentionMode,
  labels: readonly string[],
  values: readonly number[],
  size: number,
  row: number,
): string {
  if (row < 0 || row >= size) return '';
  const who = `Reading '${labels[row] ?? ''}' (position ${row})`;
  if (row === 0) {
    return `${who}: can only look at itself, ${mode === 'weights' ? 'weight' : 'score'} ${fmt(values[0])}.`;
  }
  let hi = 0;
  let lo = 0;
  for (let c = 1; c <= row; c++) {
    if (values[row * size + c] > values[row * size + hi]) hi = c;
    if (values[row * size + c] < values[row * size + lo]) lo = c;
  }
  const at = (c: number) => `'${labels[c] ?? ''}' (position ${c}), ${fmt(values[row * size + c])}`;
  if (mode === 'weights') return `${who}: strongest at ${at(hi)}.`;
  return `${who}: highest score at ${at(hi)}, lowest at ${at(lo)}.`;
}
