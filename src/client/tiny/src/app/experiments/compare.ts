import { ForwardResponse } from '../api/models';
import { tokenLabel } from '../tensor-view';

export interface CompareRow {
  readonly token: number;
  readonly label: string;
  readonly baseline: number;
  readonly modified: number;
  /** modified minus baseline: the only arithmetic the client does with model values. */
  readonly difference: number;
}

/** The probabilities of one position from a forward-shaped response, or null if the trace has no such row. */
export function probabilityRow(
  response: ForwardResponse,
  position: number,
  vocabSize: number,
): readonly number[] | null {
  const t = response.trace.find((x) => x.name === 'probabilities');
  if (!t) return null;
  const start = position * vocabSize;
  const row = t.values.slice(start, start + vocabSize);
  return row.length === vocabSize ? row : null;
}

/** Pairs the two rows by token, largest baseline probability first. Sorting and one subtraction per token. */
export function compareRows(
  baseline: readonly number[],
  modified: readonly number[],
  vocabulary: readonly string[],
): CompareRow[] {
  return baseline
    .map((b, token) => ({
      token,
      label: tokenLabel(vocabulary[token] ?? String(token)),
      baseline: b,
      modified: modified[token],
      difference: modified[token] - b,
    }))
    .sort((a, b) => b.baseline - a.baseline || a.token - b.token);
}

/** The token with the largest probability in a row (the first one wins a tie). */
export function topToken(row: readonly number[], vocabulary: readonly string[]): string {
  let best = 0;
  for (let i = 1; i < row.length; i++) if (row[i] > row[best]) best = i;
  return tokenLabel(vocabulary[best] ?? String(best));
}

export function signed(value: number): string {
  return (value > 0 ? '+' : value < 0 ? '−' : '') + Math.abs(value).toFixed(4);
}
