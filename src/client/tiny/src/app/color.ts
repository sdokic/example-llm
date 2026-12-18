export function maxAbs(values: ArrayLike<number>): number {
  let m = 0;
  for (let i = 0; i < values.length; i++) m = Math.max(m, Math.abs(values[i]));
  return m;
}

/** 0..1 strength of a value against a maximum magnitude. Used for color alpha and bar width. */
export function intensity(value: number, max: number): number {
  return max > 0 ? Math.min(1, Math.abs(value) / max) : 0;
}

export function formatValue(value: number): string {
  return value.toFixed(3);
}
