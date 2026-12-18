/**
 * Pure helpers for the attention heatmaps: a weight to a colour step, a matrix to canvas fills, a pixel to a cell,
 * a key to the next focused cell. No model math: every weight comes from the API and is only drawn and labelled.
 */

export type ThemeName = 'light' | 'dark';

/** Weights where the colour steps up. Small values get their own steps, so a head that spreads thinly is still readable. */
export const HEAT_THRESHOLDS: readonly number[] = [0.005, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75];

/** Number of colour steps, from 0 (lightest) to the last (darkest). */
export const HEAT_STEPS = HEAT_THRESHOLDS.length + 1;

/** The step of a weight: how many thresholds it reaches. Monotone, so a higher weight is never a lower step. */
export function heatStep(weight: number): number {
  let step = 0;
  for (const t of HEAT_THRESHOLDS) {
    if (weight >= t) step++;
    else break;
  }
  return step;
}

/** Lightness (percent) of a step. In the light theme more weight is darker, in the dark theme lighter, so the ramp is
 *  monotone in lightness and survives grayscale in both. */
export function heatLightness(step: number, theme: ThemeName): number {
  const t = step / (HEAT_STEPS - 1);
  return theme === 'light' ? 97 - t * 80 : 14 + t * 74;
}

/** The fill colour of a step. A single hue, only lightness changes (grayscale safe). */
export function heatColor(step: number, theme: ThemeName): string {
  return `hsl(215 70% ${heatLightness(step, theme).toFixed(1)}%)`;
}

/** Colour of the area above the diagonal (the model cannot look ahead) and of the lines drawn over it. */
export function maskColors(theme: ThemeName): { fill: string; line: string } {
  return theme === 'light' ? { fill: '#e9ecef', line: '#6c757d' } : { fill: '#2b3035', line: '#adb5bd' };
}

/** Cell size in pixels for a text of `tokens` tokens: big for short texts, at least `min` for the longest. */
export function cellSizeFor(tokens: number, target = 240, min = 3, max = 24): number {
  if (tokens < 1) return max;
  return Math.min(max, Math.max(min, Math.floor(target / tokens)));
}

/** The subset of the canvas API that the drawing uses, so a spec can count what is drawn. */
export interface DrawContext {
  fillStyle: string | CanvasGradient | CanvasPattern;
  strokeStyle: string | CanvasGradient | CanvasPattern;
  lineWidth: number;
  fillRect(x: number, y: number, w: number, h: number): void;
  beginPath(): void;
  moveTo(x: number, y: number): void;
  lineTo(x: number, y: number): void;
  stroke(): void;
  save(): void;
  restore(): void;
  clip(): void;
  closePath(): void;
}

/**
 * Draws a causal heatmap: the area above the diagonal with diagonal hatching, then one filled cell for every cell on or
 * below the diagonal, coloured by its weight step. The diagonal also gets a thin outline so it is visible without colour.
 * Returns how many weight cells were filled (tokens x (tokens + 1) / 2).
 */
export function drawHeatmap(ctx: DrawContext, matrix: readonly (readonly number[])[], cell: number, theme: ThemeName): number {
  const n = matrix.length;
  const size = n * cell;
  const mask = maskColors(theme);

  // The masked triangle: a flat fill of the whole square, then hatching clipped to the upper triangle.
  ctx.fillStyle = mask.fill;
  ctx.fillRect(0, 0, size, size);
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(0, 0);
  ctx.lineTo(size, 0);
  ctx.lineTo(size, size);
  ctx.closePath();
  ctx.clip();
  ctx.strokeStyle = mask.line;
  ctx.lineWidth = 1;
  ctx.beginPath();
  const gap = Math.max(4, cell);
  for (let offset = -size; offset < size; offset += gap) {
    ctx.moveTo(offset, size);
    ctx.lineTo(offset + size, 0);
  }
  ctx.stroke();
  ctx.restore();

  let filled = 0;
  for (let row = 0; row < n; row++) {
    for (let col = 0; col <= row; col++) {
      ctx.fillStyle = heatColor(heatStep(matrix[row][col]), theme);
      ctx.fillRect(col * cell, row * cell, cell, cell);
      filled++;
    }
  }

  // The diagonal: a staircase outline that does not depend on colour.
  ctx.strokeStyle = mask.line;
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let i = 0; i < n; i++) {
    ctx.moveTo(i * cell, i * cell);
    ctx.lineTo((i + 1) * cell, i * cell);
    ctx.lineTo((i + 1) * cell, (i + 1) * cell);
  }
  ctx.stroke();
  return filled;
}

export interface CellRef {
  row: number;
  col: number;
}

/** The cell under a pixel, or null outside the grid or above the diagonal (those cells carry no weight). */
export function cellAt(x: number, y: number, cell: number, tokens: number): CellRef | null {
  if (x < 0 || y < 0) return null;
  const col = Math.floor(x / cell);
  const row = Math.floor(y / cell);
  if (row >= tokens || col >= tokens || col > row) return null;
  return { row, col };
}

/** Moves the focused cell for an arrow key, staying inside the lower triangle and stopping at the edges. */
export function moveCell(from: CellRef, key: string, tokens: number): CellRef {
  let { row, col } = from;
  switch (key) {
    case 'ArrowLeft':
      col = Math.max(0, col - 1);
      break;
    case 'ArrowRight':
      col = Math.min(row, col + 1);
      break;
    case 'ArrowUp':
      row = Math.max(0, row - 1);
      col = Math.min(col, row);
      break;
    case 'ArrowDown':
      row = Math.min(tokens - 1, row + 1);
      break;
    case 'Home':
      col = 0;
      break;
    case 'End':
      col = row;
      break;
  }
  return { row, col };
}

/** What a screen reader and a sighted user get for a cell: "It attends to dog with weight 0.4100". */
export function cellSentence(tokens: readonly string[], matrix: readonly (readonly number[])[], row: number, col: number): string {
  const name = (i: number) => (tokens[i].trim() === '' ? 'space' : tokens[i].trim());
  return `Token ${row + 1}, ${name(row)}, attends to token ${col + 1}, ${name(col)}, with weight ${matrix[row][col].toFixed(4)}.`;
}
