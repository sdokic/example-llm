import { GenerateStep } from '../api/models';
import {
  candidates,
  charLabel,
  chosenNote,
  isExcluded,
  isForced,
  pageAround,
  producedThrough,
  stepWindow,
} from './timeline-view';

const vocab = ['a', 'b', ' ', '.'];
const step = (index: number, token: number, probabilities: number[], contextStart = 0): GenerateStep => ({
  step: index,
  token,
  text: vocab[token],
  probabilities,
  contextStart,
});

describe('timeline view helpers', () => {
  it('sorts by probability with ties going to the lower index, and sums the rest', () => {
    const s = step(0, 3, [0.25, 0.25, 0.4, 0.1]);
    const c = candidates(s, 2);
    expect(c.top.map((t) => t.token)).toEqual([2, 0]);
    expect(c.otherCount).toBe(2);
    expect(c.top.reduce((a, t) => a + t.probability, 0) + c.others).toBeCloseTo(1, 6);
    expect(c.chosenRank).toBe(3);
  });

  it('notes a chosen token that was not the most likely, and nothing otherwise', () => {
    expect(chosenNote(step(0, 1, [0.6, 0.4, 0, 0]), vocab)).toBe('chosen although “a” was more likely');
    expect(chosenNote(step(0, 0, [0.6, 0.4, 0, 0]), vocab)).toBeNull();
    expect(chosenNote(step(0, 0, [0, 0, 0.5, 0.5]), vocab)).toContain('“space”');
  });

  it('labels excluded only when top-k is set below the vocabulary size and the probability is 0', () => {
    expect(isExcluded(0, 2, 4)).toBeTrue();
    expect(isExcluded(0.1, 2, 4)).toBeFalse();
    expect(isExcluded(0, null, 4)).toBeFalse();
    expect(isExcluded(0, 4, 4)).toBeFalse();
  });

  it('detects forced choices for temperature 0 and top-k 1', () => {
    expect(isForced({ temperature: 0, topK: null })).toBeTrue();
    expect(isForced({ temperature: 1, topK: 1 })).toBeTrue();
    expect(isForced({ temperature: 1, topK: 3 })).toBeFalse();
  });

  it('keeps space and period legible', () => {
    expect(charLabel(' ')).toEqual({ symbol: '␣', name: 'space' });
    expect(charLabel('.')).toEqual({ symbol: '.', name: 'period' });
    expect(charLabel('e').name).toBe('e');
  });

  it('computes the window a step read and the text produced so far', () => {
    const steps = [step(0, 0, [], 0), step(1, 1, [], 1), step(2, 0, [], 2)];
    expect(stepWindow('xy', steps, 0)).toBe('xy');
    expect(stepWindow('xy', steps, 2)).toBe('ab'); // 'xyab' read from character 2
    expect(producedThrough(steps, 1)).toBe('ab');
  });

  it('pages entries around an offset', () => {
    expect(pageAround(10, 50, 0)).toEqual({ from: 0, to: 10 });
    expect(pageAround(120, 50, 70)).toEqual({ from: 70, to: 120 });
    expect(pageAround(120, 50, 999)).toEqual({ from: 70, to: 120 });
    expect(pageAround(120, 50, -5)).toEqual({ from: 0, to: 50 });
  });
});
