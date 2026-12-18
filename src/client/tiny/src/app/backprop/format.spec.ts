import { signWord, signed, signedDecimal, strength } from './format';

describe('gradient formatting', () => {
  it('always writes the sign, except for zero', () => {
    expect(signed(0.5)).toBe('+0.500');
    expect(signed(-0.5)).toBe('-0.500');
    expect(signed(0)).toBe('0');
    expect(signed(0.00002)).toBe('+2.00e-5');
    expect(signed(-12345)).toBe('-1.23e+4');
  });

  it('writes gradients as plain decimals with a floor', () => {
    expect(signedDecimal(0.00426)).toBe('+0.00426');
    expect(signedDecimal(-0.0195)).toBe('-0.0195');
    expect(signedDecimal(5.88e-6)).toBe('+0.0000058800');
    expect(signedDecimal(1.59e-9)).toBe('+0.0000000016');
    expect(signedDecimal(-9.99e-12)).toBe('-<0.0000000001');
    expect(signedDecimal(0)).toBe('0');
  });

  it('names the sign in words', () => {
    expect(signWord(1)).toBe('positive');
    expect(signWord(-1)).toBe('negative');
    expect(signWord(0)).toBe('zero');
  });

  it('measures strength against the largest magnitude', () => {
    expect(strength(-2, 4)).toBe(0.5);
    expect(strength(9, 4)).toBe(1);
    expect(strength(1, 0)).toBe(0);
  });
});
