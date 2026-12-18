import { SPACING, arcLayout, strokeWidth } from './arc-layout';

describe('arcLayout', () => {
  // 3 positions; row 2 has a weight of 0, a small one and a large one.
  const weights = [1, 0, 0, 0.5, 0.5, 0, 0, 0.04, 0.96];

  it('draws an arc to itself and each earlier position, and marks later ones', () => {
    const first = arcLayout(weights, 3, 0);
    expect(first.arcs.length).toBe(1);
    expect(first.nodes.map((n) => n.later)).toEqual([false, true, true]);
    expect(arcLayout(weights, 3, 2).arcs.map((a) => a.position)).toEqual([0, 1, 2]);
  });

  it('makes thickness grow with the weight, with a visible line at 0', () => {
    expect(strokeWidth(0)).toBeGreaterThan(0);
    expect(strokeWidth(0.04)).toBeGreaterThan(strokeWidth(0));
    expect(strokeWidth(1)).toBeGreaterThan(strokeWidth(0.5));
    expect(arcLayout(weights, 3, 2).arcs.map((a) => a.width)).toEqual([0, 0.04, 0.96].map(strokeWidth));
  });

  it('prints only weights from 0.05 up', () => {
    expect(arcLayout(weights, 3, 2).arcs.map((a) => a.printed)).toEqual([false, false, true]);
  });

  it('spaces 16 positions and their printed weights apart', () => {
    const layout = arcLayout(new Array(256).fill(0.0625), 16, 15);
    expect(layout.nodes[1].x - layout.nodes[0].x).toBe(SPACING);
    const ys = layout.arcs.map((a) => a.labelY).sort((a, b) => a - b);
    expect(ys.every((y, i) => i === 0 || y - ys[i - 1] >= 12)).toBeTrue();
    expect(ys[0]).toBeGreaterThan(10);
  });
});
