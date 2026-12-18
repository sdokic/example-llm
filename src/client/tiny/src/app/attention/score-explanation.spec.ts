import { CHECK_TOLERANCE, explainScore, fmt, fmtShort } from './score-explanation';

// The x4 / f2 example from the case: head size 4, so the divisor is 2.
const Q_X = [0.652, -1.451, -3.444, 1.765];
const K_F = [3.418, -3.331, -3.009, 2.796];

/** Five positions; only row 4 and column 2 matter for the example, other numbers are filler. */
function example(scoreAt42: number) {
  const n = 5;
  const q = Array.from({ length: n * 4 }, () => 0);
  const k = Array.from({ length: n * 4 }, () => 0);
  Q_X.forEach((v, i) => (q[4 * 4 + i] = v));
  K_F.forEach((v, i) => (k[2 * 4 + i] = v));
  const scores = Array.from({ length: n * n }, () => 0);
  scores[4 * n + 2] = scoreAt42;
  return { head: 0, row: 4, col: 2, q, k, headSize: 4, size: n, scores };
}

describe('explainScore', () => {
  it('reproduces the x4 / f2 example: about 11.18', () => {
    // The vectors in the example are rounded to 3 decimals, so the exact sum is 22.35975, not 22.356 / 11.178.
    // The trace holds full precision values; here the trace score is the one these rounded inputs give.
    const e = explainScore(example(11.17988))!;
    expect(e.masked).toBeFalse();
    expect(e.divisor).toBe(2);
    expect(e.terms.length).toBe(4);
    expect(e.terms[1].product).toBeCloseTo(-1.451 * -3.331, 6);
    expect(e.dot).toBeCloseTo(22.36, 2);
    expect(e.scaled).toBeCloseTo(11.18, 2);
    expect(fmt(11.178)).toBe('11.178');
    expect(e.matches).toBeTrue();
  });

  it('warns when the trace score differs by more than the tolerance', () => {
    const e = explainScore(example(11.17988 + 10 * CHECK_TOLERANCE))!;
    expect(e.matches).toBeFalse();
    expect(e.difference).toBeGreaterThan(CHECK_TOLERANCE);
  });

  it('explains a later position as masked, with no calculation', () => {
    const e = explainScore({ ...example(0), row: 1, col: 3 })!;
    expect(e.masked).toBeTrue();
    expect(e.terms.length).toBe(0);
    expect(e.softmax).toBeNull();
  });

  it('treats the diagonal as a normal cell', () => {
    expect(explainScore({ ...example(0), row: 2, col: 2 })!.masked).toBeFalse();
  });

  it('returns null for a cell that no longer exists or missing trace values', () => {
    expect(explainScore({ ...example(0), row: 9 })).toBeNull();
    expect(explainScore({ ...example(0), q: [] })).toBeNull();
  });

  it('shows the softmax steps and checks them against the reported weight', () => {
    const n = 2;
    const scores = [0.5, 9, -0.25, 0.75];
    const exps = [Math.exp(-1), 1];
    const w = exps[0] / (exps[0] + exps[1]);
    const input = { head: 0, row: 1, col: 0, q: [1, 2, 0.5, -1], k: [0.5, 0.25, 3, -1], headSize: 2, size: n, scores };
    const e = explainScore({ ...input, weights: [1, 0, w, 1 - w] })!;
    expect(e.softmax!.scores).toEqual([-0.25, 0.75]);
    expect(e.softmax!.max).toBe(0.75);
    expect(e.softmax!.weight).toBeCloseTo(w, 6);
    expect(e.softmax!.matches).toBeTrue();
    expect(explainScore({ ...input, weights: [1, 0, 0.9, 0.1] })!.softmax!.matches).toBeFalse();
  });

  it('formats with a real minus sign and trims the divisor', () => {
    expect(fmt(-1.4506)).toBe('−1.451');
    expect(fmtShort(2)).toBe('2');
    expect(fmtShort(1.4142)).toBe('1.414');
  });
});
