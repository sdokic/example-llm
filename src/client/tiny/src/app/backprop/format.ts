/** A gradient with an explicit sign, so the sign never depends on color. Zero has no sign. */
export function signed(value: number): string {
  if (value === 0) return '0';
  const sign = value > 0 ? '+' : '-';
  const abs = Math.abs(value);
  return sign + (abs < 1e-3 || abs >= 1e4 ? abs.toExponential(2) : abs.toPrecision(3));
}

/** Smallest gradient shown as a plain decimal; anything below reads as "<0.0000000001". */
export const DECIMAL_FLOOR = 1e-10;

/** A gradient with an explicit sign, always as a plain decimal (10 places at most, with a floor). */
export function signedDecimal(value: number): string {
  if (value === 0) return '0';
  const sign = value > 0 ? '+' : '-';
  const abs = Math.abs(value);
  if (abs >= 1e4) return sign + abs.toExponential(2);
  if (abs >= 1e-3) return sign + abs.toPrecision(3);
  if (abs >= DECIMAL_FLOOR) return sign + abs.toFixed(10);
  return sign + '<0.0000000001';
}

/** Words for a screen reader. */
export function signWord(value: number): string {
  return value > 0 ? 'positive' : value < 0 ? 'negative' : 'zero';
}

/** Background strength 0..1 for a value against the largest magnitude of its table. */
export function strength(value: number, max: number): number {
  return max > 0 ? Math.min(1, Math.abs(value) / max) : 0;
}
