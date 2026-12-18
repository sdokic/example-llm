/** Pure layout helpers for the Q/K/V matrix table. No model math: grouping and display strength only. */

export interface HeadGroup {
   readonly head: number;
   /** First model dimension of the head (inclusive). */
   readonly start: number;
   /** Number of columns the head spans. */
   readonly span: number;
}

/** Which columns belong to which head. Column c belongs to head floor(c / headSize). */
export function headGroups(dModel: number, headSize: number): HeadGroup[] {
   if (dModel <= 0 || headSize <= 0) return [];
   const groups: HeadGroup[] = [];
   for (let start = 0, head = 0; start < dModel; start += headSize, head++) {
      groups.push({ head, start, span: Math.min(headSize, dModel - start) });
   }
   return groups;
}

export function headOfColumn(column: number, headSize: number): number {
   return headSize > 0 ? Math.floor(column / headSize) : 0;
}

/** Tint strength in 0..1: absolute value relative to the largest absolute value of the shown matrix. */
export function tintStrength(value: number, maxAbs: number): number {
   if (!(maxAbs > 0) || !Number.isFinite(value)) return 0;
   return Math.min(1, Math.abs(value) / maxAbs);
}

export function maxAbs(values: readonly number[]): number {
   let m = 0;
   for (const v of values) if (Number.isFinite(v) && Math.abs(v) > m) m = Math.abs(v);
   return m;
}

export type QkvKind = 'q' | 'k' | 'v';

export interface QkvTab {
   readonly kind: QkvKind;
   readonly name: string;
   readonly short: string;
   readonly caption: string;
}

export const QKV_TABS: readonly QkvTab[] = [
   {
      kind: 'q',
      name: 'Query',
      short: 'Q',
      caption: 'Query: what each position is looking for? It is compared with the keys of earlier positions.',
   },
   {
      kind: 'k',
      name: 'Key',
      short: 'K',
      caption: 'Key: what each position offers to be matched. A query and a key give an attention score.',
   },
   {
      kind: 'v',
      name: 'Value',
      short: 'V',
      caption: 'Value: the content that is mixed together once the attention weights are known.',
   },
];
