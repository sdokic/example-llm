import { NamedTensor } from '../api/models';
import { explainNeuron, explainOutput, gelu } from './ffn-explanation';
import { PLOT, curveLayout } from './gelu-curve';

// dModel 2, 3 hidden neurons, 2 positions. Non-square, non-symmetric weights.
const t = (name: string, values: number[]): NamedTensor => ({ name, shape: [values.length], values });
const pre = [0, 0, 0, 1 * 1 + 2 * 4 + 0.5, 1 * 2 + 2 * 5 - 20, 1 * 3 + 2 * 6];
const act = pre.map(gelu);
const out = [0, 0, act[3] * 1 + act[4] * 3 + act[5] * 5 + 1, act[3] * 2 + act[4] * 4 + act[5] * 6 - 1];
export const TRACE = [
  t('block0.ln2', [0, 0, 1, 2]),
  t('block0.ffn.pre', pre),
  t('block0.ffn.act', act),
  t('block0.ffn.out', out),
];
export const FFN_WEIGHTS = [
  t('block0.ffn.w1', [1, 2, 3, 4, 5, 6]),
  t('block0.ffn.b1', [0.5, -20, 0]),
  t('block0.ffn.w2', [1, 2, 3, 4, 5, 6]),
  t('block0.ffn.b2', [1, -1]),
];

describe('feed-forward explanation', () => {
  it('has GELU values for negative, zero and positive inputs', () => {
    expect(gelu(0)).toBe(0);
    expect(gelu(1)).toBeCloseTo(0.8411, 3);
    expect(gelu(-1)).toBeCloseTo(-0.1589, 3);
  });

  it('builds a hidden neuron from a column of w1, the bias and GELU', () => {
    const n = explainNeuron(TRACE, FFN_WEIGHTS, 2, 3, 1, 1)!;
    expect(n.terms.map((x) => [x.input, x.weight])).toEqual([[1, 2], [2, 5]]);
    expect(n.bias).toBe(-20);
    expect(n.result).toEqual({ computed: -8, traced: -8, matches: true });
    expect(n.gelu.matches).toBeTrue();
  });

  it('builds an output from the activations, a column of w2 and the bias', () => {
    const o = explainOutput(TRACE, FFN_WEIGHTS, 2, 3, 1, 1)!;
    expect(o.terms.map((x) => x.weight)).toEqual([2, 4, 6]);
    expect(o.bias).toBe(-1);
    expect(o.result.matches).toBeTrue();
  });

  it('reports a mismatch', () => {
    const wrong = TRACE.map((x) => (x.name === 'block0.ffn.pre' ? t(x.name, pre.map((v) => v + 0.01)) : x));
    expect(explainNeuron(wrong, FFN_WEIGHTS, 2, 3, 1, 0)!.result.matches).toBeFalse();
  });

  it('returns null for missing data or a selection that does not exist', () => {
    expect(explainNeuron(TRACE, [], 2, 3, 1, 0)).toBeNull();
    expect(explainNeuron(TRACE, FFN_WEIGHTS, 2, 3, 2, 0)).toBeNull();
    expect(explainNeuron(TRACE, FFN_WEIGHTS, 2, 3, 1, 3)).toBeNull();
    expect(explainOutput(TRACE.slice(0, 2), FFN_WEIGHTS, 2, 3, 1, 0)).toBeNull();
  });

  it('keeps every curve point inside the plot, also for extreme values', () => {
    const layout = curveLayout([-20, 0, 15], [-20, 0, 15].map(gelu));
    expect(layout.range).toBe(20);
    for (const p of layout.points) {
      expect(p.x).toBeGreaterThanOrEqual(0);
      expect(p.x).toBeLessThanOrEqual(PLOT.width);
      expect(p.y).toBeGreaterThanOrEqual(0);
      expect(p.y).toBeLessThanOrEqual(PLOT.height);
    }
  });
});
