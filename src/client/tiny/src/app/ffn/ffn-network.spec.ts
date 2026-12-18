import { NamedTensor } from '../api/models';
import { networkLayout } from './ffn-network';

const t = (name: string, values: number[]): NamedTensor => ({ name, shape: [values.length], values });
const trace = [t('block0.ln2', [1, -2]), t('block0.ffn.act', [0, 0.5, 1]), t('block0.ffn.out', [4, -1])];
const weights = [t('block0.ffn.w1', [1, 2, 3, 4, 5, -6]), t('block0.ffn.w2', [0, 1, 2, 3, -4, 5])];

describe('networkLayout', () => {
  const net = networkLayout(trace, weights, 2, 3, 0)!;
  const line = (i: number) => {
    const l = net.lines[i];
    return [l.from.column, l.from.index, l.to.column, l.to.index, l.weight];
  };

  it('has one node per value and one line per weight', () => {
    expect(net.nodes.length).toBe(7);
    expect(net.lines.length).toBe(12);
  });

  it('connects the correct nodes, reading both matrices row-major', () => {
    expect(line(1)).toEqual(['in', 0, 'hidden', 1, 2]);
    expect(line(3)).toEqual(['in', 1, 'hidden', 0, 4]);
    expect(line(7)).toEqual(['hidden', 0, 'out', 1, 1]);
    expect(line(10)).toEqual(['hidden', 2, 'out', 0, -4]);
  });

  it('scales widths by size, not sign, and node strength per column', () => {
    expect(net.lines[5].width).toBeCloseTo(3);
    expect(net.lines[6].width).toBeCloseTo(0.2);
    expect(net.nodes[0].strength).toBeCloseTo(0.5);
    expect(net.nodes[1].strength).toBe(1);
  });

  it('keeps nodes inside the drawing', () => {
    for (const n of net.nodes) {
      expect(n.y).toBeGreaterThan(net.radius);
      expect(n.y).toBeLessThan(net.height - net.radius);
    }
  });

  it('handles all-zero weights and values', () => {
    const zero = (list: NamedTensor[]) => list.map((x) => t(x.name, x.values.map(() => 0)));
    const flat = networkLayout(zero(trace), zero(weights), 2, 3, 0)!;
    expect(flat.lines.every((l) => l.width === 0.2)).toBeTrue();
    expect(flat.nodes.every((n) => n.strength === 0)).toBeTrue();
  });

  it('returns null when data is missing', () => {
    expect(networkLayout([], weights, 2, 3, 0)).toBeNull();
    expect(networkLayout(trace, [], 2, 3, 0)).toBeNull();
    expect(networkLayout(trace, weights, 2, 3, 1)).toBeNull();
  });
});
