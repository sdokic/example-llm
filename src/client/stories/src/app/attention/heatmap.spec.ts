import {
  DrawContext,
  HEAT_STEPS,
  HEAT_THRESHOLDS,
  cellAt,
  cellSentence,
  cellSizeFor,
  drawHeatmap,
  heatColor,
  heatLightness,
  heatStep,
  moveCell,
} from './heatmap';

class FakeContext implements DrawContext {
  fillStyle: string | CanvasGradient | CanvasPattern = '';
  strokeStyle: string | CanvasGradient | CanvasPattern = '';
  lineWidth = 1;
  fills: { x: number; y: number; w: number; h: number; style: unknown }[] = [];
  clips = 0;
  strokes = 0;
  fillRect(x: number, y: number, w: number, h: number): void {
    this.fills.push({ x, y, w, h, style: this.fillStyle });
  }
  beginPath(): void {}
  moveTo(): void {}
  lineTo(): void {}
  stroke(): void {
    this.strokes++;
  }
  save(): void {}
  restore(): void {}
  clip(): void {
    this.clips++;
  }
  closePath(): void {}
}

const causal = (n: number) => Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (j <= i ? 1 / (i + 1) : 0)));

describe('heat scale', () => {
  it('puts 0 at the lightest step and 1 at the darkest, and never goes down as the weight goes up', () => {
    expect(heatStep(0)).toBe(0);
    expect(heatStep(1)).toBe(HEAT_STEPS - 1);
    let last = 0;
    for (let w = 0; w <= 1; w += 0.001) {
      const s = heatStep(w);
      expect(s).toBeGreaterThanOrEqual(last);
      last = s;
    }
  });

  it('gives small weights their own steps', () => {
    expect(heatStep(0.004)).toBe(0);
    expect(heatStep(0.006)).toBe(1);
    expect(heatStep(0.03)).toBe(2);
    expect(HEAT_THRESHOLDS.length + 1).toBe(HEAT_STEPS);
  });

  it('changes lightness monotonically in both themes (so grayscale keeps the order)', () => {
    const light = Array.from({ length: HEAT_STEPS }, (_, s) => heatLightness(s, 'light'));
    const dark = Array.from({ length: HEAT_STEPS }, (_, s) => heatLightness(s, 'dark'));
    expect(light).toEqual([...light].sort((a, b) => b - a)); // darker with more weight
    expect(dark).toEqual([...dark].sort((a, b) => a - b)); // lighter with more weight
    expect(new Set(light).size).toBe(HEAT_STEPS);
    expect(heatColor(0, 'light')).not.toBe(heatColor(1, 'light'));
  });
});

describe('drawHeatmap', () => {
  it('fills only the cells on or below the diagonal, one per cell, and none above', () => {
    const ctx = new FakeContext();
    const n = 5;
    const filled = drawHeatmap(ctx, causal(n), 6, 'light');
    expect(filled).toBe((n * (n + 1)) / 2);
    const cells = ctx.fills.slice(1); // the first fill is the background of the whole square
    expect(cells.length).toBe(15);
    expect(cells.every((c) => c.x <= c.y)).toBeTrue(); // column <= row
    expect(cells.every((c) => c.w === 6 && c.h === 6)).toBeTrue();
  });

  it('hatches the masked triangle (clipped) and outlines the diagonal', () => {
    const ctx = new FakeContext();
    drawHeatmap(ctx, causal(4), 5, 'dark');
    expect(ctx.clips).toBe(1);
    expect(ctx.strokes).toBe(2); // the hatching and the diagonal staircase
    expect(ctx.fills[0]).toEqual(jasmine.objectContaining({ x: 0, y: 0, w: 20, h: 20 }));
  });

  it('colours a cell by the step of its weight', () => {
    const ctx = new FakeContext();
    drawHeatmap(ctx, [[1, 0], [0.5, 0.5]], 4, 'light');
    const [, a, b, c] = ctx.fills;
    expect(a.style).toBe(heatColor(heatStep(1), 'light'));
    expect(b.style).toBe(heatColor(heatStep(0.5), 'light'));
    expect(c.style).toBe(b.style);
  });

  it('draws 128 x 128 as 8,256 fills in one pass', () => {
    const ctx = new FakeContext();
    expect(drawHeatmap(ctx, causal(128), 3, 'light')).toBe(8256);
  });
});

describe('cell size and lookup', () => {
  it('shrinks with the token count, never below 3 px and never above 24 px', () => {
    expect(cellSizeFor(5)).toBe(24);
    expect(cellSizeFor(20)).toBe(12);
    expect(cellSizeFor(128)).toBe(3);
    expect(cellSizeFor(500)).toBe(3);
    expect(cellSizeFor(0)).toBe(24);
    expect(cellSizeFor(128, 640, 6, 28)).toBe(6);
  });

  it('finds the cell under a pixel and ignores the masked triangle and the outside', () => {
    expect(cellAt(0, 0, 10, 4)).toEqual({ row: 0, col: 0 });
    expect(cellAt(25, 35, 10, 4)).toEqual({ row: 3, col: 2 });
    expect(cellAt(35, 5, 10, 4)).toBeNull(); // above the diagonal
    expect(cellAt(45, 5, 10, 4)).toBeNull(); // outside
    expect(cellAt(-1, 5, 10, 4)).toBeNull();
  });
});

describe('moving the focused cell', () => {
  it('stays inside the lower triangle and stops at the edges', () => {
    expect(moveCell({ row: 2, col: 2 }, 'ArrowRight', 5)).toEqual({ row: 2, col: 2 }); // the diagonal is the right edge
    expect(moveCell({ row: 2, col: 1 }, 'ArrowRight', 5)).toEqual({ row: 2, col: 2 });
    expect(moveCell({ row: 2, col: 0 }, 'ArrowLeft', 5)).toEqual({ row: 2, col: 0 });
    expect(moveCell({ row: 0, col: 0 }, 'ArrowUp', 5)).toEqual({ row: 0, col: 0 });
    expect(moveCell({ row: 4, col: 4 }, 'ArrowDown', 5)).toEqual({ row: 4, col: 4 });
  });

  it('pulls the column back when moving up past the diagonal', () => {
    expect(moveCell({ row: 3, col: 3 }, 'ArrowUp', 5)).toEqual({ row: 2, col: 2 });
    expect(moveCell({ row: 3, col: 1 }, 'ArrowUp', 5)).toEqual({ row: 2, col: 1 });
  });

  it('moves down keeping the column, and Home and End jump along the row', () => {
    expect(moveCell({ row: 1, col: 1 }, 'ArrowDown', 5)).toEqual({ row: 2, col: 1 });
    expect(moveCell({ row: 3, col: 1 }, 'Home', 5)).toEqual({ row: 3, col: 0 });
    expect(moveCell({ row: 3, col: 1 }, 'End', 5)).toEqual({ row: 3, col: 3 });
  });
});

describe('cellSentence', () => {
  const tokens = ['The', ' dog', ' ran'];
  const matrix = [[1, 0, 0], [0.25, 0.75, 0], [0.1, 0.2, 0.7]];

  it('says which token attends to which, with the weight', () => {
    expect(cellSentence(tokens, matrix, 1, 0)).toBe('Token 2, dog, attends to token 1, The, with weight 0.2500.');
  });

  it('is right for the first and the last cell', () => {
    expect(cellSentence(tokens, matrix, 0, 0)).toBe('Token 1, The, attends to token 1, The, with weight 1.0000.');
    expect(cellSentence(tokens, matrix, 2, 2)).toBe('Token 3, ran, attends to token 3, ran, with weight 0.7000.');
  });

  it('names a blank token as space', () => {
    expect(cellSentence([' '], [[1]], 0, 0)).toContain('space');
  });
});
