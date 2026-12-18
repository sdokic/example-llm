import { maxAbs } from '../color';
import { MapTensor } from './layout';

/** A flattened weight state, as `flattenWeights` produces it. */
export interface FlatState {
  readonly tensors: readonly MapTensor[];
  readonly values: Float32Array;
}

export interface Difference {
  /** `later - earlier` per flat index. */
  readonly values: Float32Array;
  /** The largest absolute difference (0 when nothing changed). */
  readonly max: number;
}

export interface TensorChange {
  readonly name: string;
  readonly shape: readonly number[];
  readonly count: number;
  readonly mean: number;
  readonly largest: number;
  /** Index inside the tensor of the largest absolute change (the lowest on ties). */
  readonly largestIndex: number;
  readonly offset: number;
}

function countOf(shape: readonly number[]): number {
  return shape.reduce((a, b) => a * b, 1);
}

/** Null when both states have the same tensor names, order and shapes; otherwise the reason in words. */
export function layoutMismatch(a: FlatState, b: FlatState): string | null {
  if (a.tensors.length !== b.tensors.length) {
    return `The two states have different tensors (${a.tensors.length} and ${b.tensors.length}).`;
  }
  for (let i = 0; i < a.tensors.length; i++) {
    const x = a.tensors[i];
    const y = b.tensors[i];
    if (x.name !== y.name) return `Tensor ${i + 1} is ${x.name} in one state and ${y.name} in the other.`;
    if (x.shape.length !== y.shape.length || x.shape.some((d, k) => d !== y.shape[k])) {
      return `Tensor ${x.name} has shape ${x.shape.join(' x ')} in one state and ${y.shape.join(' x ')} in the other.`;
    }
  }
  if (a.values.length !== b.values.length) return 'The two states have different numbers of parameters.';
  return null;
}

/** later minus earlier for every parameter, or the reason the states cannot be compared. Never a partial result. */
export function differenceOf(earlier: FlatState, later: FlatState): Difference | { error: string } {
  const error = layoutMismatch(earlier, later);
  if (error) return { error };
  const values = new Float32Array(earlier.values.length);
  for (let i = 0; i < values.length; i++) values[i] = later.values[i] - earlier.values[i];
  return { values, max: maxAbs(values) };
}

/** Per tensor: parameter count, mean absolute change and the largest one, sorted by largest change (then by name order). */
export function tensorSummary(tensors: readonly MapTensor[], diff: Float32Array): TensorChange[] {
  const rows = tensors.map((t, order) => {
    const count = countOf(t.shape);
    let sum = 0;
    let largest = 0;
    let largestIndex = 0;
    for (let i = 0; i < count; i++) {
      const a = Math.abs(diff[t.offset + i]);
      sum += a;
      if (a > largest) {
        largest = a;
        largestIndex = i;
      }
    }
    return { order, row: { name: t.name, shape: t.shape, count, mean: count > 0 ? sum / count : 0, largest, largestIndex, offset: t.offset } };
  });
  return rows.sort((p, q) => q.row.largest - p.row.largest || p.order - q.order).map((r) => r.row);
}
