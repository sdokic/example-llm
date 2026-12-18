import { NamedTensor } from '../api/models';
import { CHECK_TOLERANCE } from '../attention/score-explanation';
import { Checked } from '../ffn/ffn-explanation';

export interface EmbeddingSum {
  /** tok_emb[ tokenId ][ dimension ] */
  readonly token: number;
  /** pos_emb[ position ][ dimension ] */
  readonly place: number;
  /** token + place against the traced embedding_sum. */
  readonly result: Checked;
}

/** embedding_sum[position][d] = tok_emb[tokenId][d] + pos_emb[position][d]. Null when a value is missing. */
export function explainEmbedding(
  trace: readonly NamedTensor[],
  weights: readonly NamedTensor[],
  dModel: number,
  tokenId: number,
  position: number,
  dimension: number,
): EmbeddingSum | null {
  if (dimension < 0 || dimension >= dModel || tokenId < 0 || position < 0) return null;
  const token = weights.find((t) => t.name === 'tok_emb')?.values[tokenId * dModel + dimension];
  const place = weights.find((t) => t.name === 'pos_emb')?.values[position * dModel + dimension];
  const traced = trace.find((t) => t.name === 'embedding_sum')?.values[position * dModel + dimension];
  if (token === undefined || place === undefined || traced === undefined) return null;
  const computed = token + place;
  return { token, place, result: { computed, traced, matches: Math.abs(computed - traced) <= CHECK_TOLERANCE } };
}
