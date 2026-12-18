import { contextSegments, reusePlan } from './generation-view';

describe('contextSegments', () => {
  it('is null before the first token', () => {
    expect(contextSegments('the ', '', 0)).toBeNull();
  });

  it('excludes the newest token from its own input', () => {
    expect(contextSegments('the ', 'c', 0)).toEqual({ outside: '', window: 'the ', latest: 'c' });
  });

  it('marks text the window has moved past', () => {
    const prompt = 'abcdefghijklmnop'; // exactly the context length
    expect(contextSegments(prompt, 'q', 0)).toEqual({ outside: '', window: prompt, latest: 'q' });
    expect(contextSegments(prompt, 'qr', 1)).toEqual({ outside: 'a', window: 'bcdefghijklmnopq', latest: 'r' });
  });

  it('keeps spaces exactly', () => {
    expect(contextSegments('a ', ' b', 0)).toEqual({ outside: '', window: 'a  ', latest: 'b' });
  });
});

describe('reusePlan', () => {
  it('uses a result that fits as it is', () => {
    expect(reusePlan('abcd', 4)).toEqual({ text: 'abcd', omitted: 0 });
  });

  it('keeps the last characters of a longer result', () => {
    expect(reusePlan('abcdef', 4)).toEqual({ text: 'cdef', omitted: 2 });
    expect(reusePlan('a b c', 3)).toEqual({ text: 'b c', omitted: 2 });
  });
});
