import { lossChange } from './training-summary';

describe('reported loss changes', () => {
  for (const [current, initial, expected] of [
    [2, 3, '-1.0000 (lower)'],
    [3, 2, '+1.0000 (higher)'],
    [0, 0, '0.0000 (unchanged)'],
    [1, 0, '+1.0000 (higher)'],
    [1.000001, 1, '<0.0001 higher'],
    [0.999999, 1, '<0.0001 lower'],
    [null, 1, 'Unavailable'],
    [1, null, 'Unavailable'],
    [null, null, 'Unavailable'],
  ] as const) it(`compares ${current} with ${initial} as ${expected}`, () => {
    expect(lossChange(current, initial)).toBe(expected);
  });
});
