/** Data addressing and formatting for the parameter map and the numeric values view. Not model math. */
import { dims } from './layout';

export const PAGE_SIZE = 50;

/** The shortest decimal string that reads back as the same float32 value (round trip), keeping the sign. */
export function exactValue(value: number): string {
  if (!Number.isFinite(value)) return String(value);
  if (Object.is(value, -0)) return '-0';
  for (let digits = 1; digits <= 9; digits++) {
    const text = Number(value.toPrecision(digits));
    if (Math.fround(text) === Math.fround(value)) return String(text);
  }
  return String(value);
}

/** Case-insensitive substring filter of tensor names. A blank query keeps every name. */
export function filterNames(names: readonly string[], query: string): string[] {
  const q = query.trim().toLowerCase();
  return q === '' ? [...names] : names.filter((n) => n.toLowerCase().includes(q));
}

export type IndexResult = { ok: true; index: number } | { ok: false; message: string };

/** Validates a typed tensor-local index: a whole number from 0 to count - 1. */
export function parseLocalIndex(raw: string, count: number): IndexResult {
  const text = raw.trim();
  if (count <= 0) return { ok: false, message: 'This tensor has no values.' };
  const range = `from 0 to ${count - 1}`;
  if (text === '') return { ok: false, message: `Enter an index ${range}.` };
  if (!/^[+-]?\d+(\.\d+)?$/.test(text)) return { ok: false, message: `The index must be a whole number ${range}.` };
  const n = Number(text);
  if (!Number.isInteger(n)) return { ok: false, message: `The index must be a whole number, not a fraction (${range}).` };
  if (n < 0) return { ok: false, message: `The index cannot be negative (${range}).` };
  if (n >= count) return { ok: false, message: `The index is out of range. Use a number ${range}.` };
  return { ok: true, index: n };
}

export function pageCount(count: number, size = PAGE_SIZE): number {
  return Math.max(1, Math.ceil(count / size));
}

/** Zero-based page that holds a tensor-local index. */
export function pageOf(index: number, size = PAGE_SIZE): number {
  return Math.floor(index / size);
}

/** Half-open local index range [start, end) of a page, clamped to the tensor. */
export function pageRange(count: number, page: number, size = PAGE_SIZE): { start: number; end: number } {
  const last = pageCount(count, size) - 1;
  const p = Math.min(Math.max(0, page), last);
  return { start: Math.min(count, p * size), end: Math.min(count, (p + 1) * size) };
}

/** Displayed row and column of a tensor-local index (tensors with more than two dimensions are flattened). */
export function rowCol(shape: readonly number[], index: number): { row: number; col: number } {
  const { cols } = dims(shape);
  return { row: Math.floor(index / cols), col: index % cols };
}

export function countOf(shape: readonly number[]): number {
  return shape.reduce((a, b) => a * b, 1);
}
