import { NamedTensor } from '../api/models';
import { explainSoftmax } from './softmax-explanation';

const trace = (logits: number[], probabilities: number[]): NamedTensor[] => [
  { name: 'logits', shape: [1, logits.length], values: logits },
  { name: 'probabilities', shape: [1, probabilities.length], values: probabilities },
];

describe('explainSoftmax', () => {
  it('recomputes the probability from the logits', () => {
    const e = explainSoftmax(trace([0, Math.log(3)], [0.25, 0.75]), 2, 0, 0)!;
    expect(e.largest).toBeCloseTo(Math.log(3), 6);
    expect(e.sum).toBeCloseTo(4 / 3, 6);
    expect(e.total).toBeCloseTo(1, 6);
    expect(e.result.computed).toBeCloseTo(0.25, 6);
    expect(e.result.matches).toBeTrue();
  });

  it('does not overflow on large logits', () => {
    expect(explainSoftmax(trace([1000, 1000], [0.5, 0.5]), 2, 0, 1)!.result.computed).toBeCloseTo(0.5, 6);
  });

  it('reports a mismatch and missing data', () => {
    expect(explainSoftmax(trace([0, 0], [0.9, 0.1]), 2, 0, 0)!.result.matches).toBeFalse();
    expect(explainSoftmax([], 2, 0, 0)).toBeNull();
    expect(explainSoftmax(trace([0, 0], [0.5, 0.5]), 2, 1, 0)).toBeNull();
    expect(explainSoftmax(trace([0, 0], [0.5, 0.5]), 2, 0, 2)).toBeNull();
  });
});
