import { ValidationError } from '../api/api.service';
import { NumberLimit } from '../api/models';

/** Describes a limit in words, from the server's own metadata. */
export function describeLimit(limit: NumberLimit): string {
  const kind = limit.integer ? 'a whole number' : 'a number';
  if (limit.minExclusive && !limit.integer) return `${kind} above ${limit.min} and at most ${limit.max}`;
  const min = limit.minExclusive ? limit.min + 1 : limit.min;
  return `${kind} from ${min} to ${limit.max}`;
}

/**
 * Checks one numeric field against the server's limit. Null means blank (or text a number input cannot read).
 * A blank optional field is fine because the server then uses its default; zero is a value, never "blank".
 * The server stays the authority: this only gives feedback before a request.
 */
export function checkNumber(value: number | null | undefined, limit: NumberLimit, optional: boolean): string | null {
  if (value === null || value === undefined) {
    return optional ? null : `Enter ${describeLimit(limit)}.`;
  }
  if (typeof value !== 'number' || !Number.isFinite(value)) return `Enter ${describeLimit(limit)}.`;
  if (limit.integer && !Number.isInteger(value)) return `Must be ${describeLimit(limit)}.`;
  const aboveMin = limit.minExclusive ? value > limit.min : value >= limit.min;
  if (!aboveMin || value > limit.max) return `Must be ${describeLimit(limit)}.`;
  return null;
}

/** A seed the browser can hold exactly. The API accepts 64-bit seeds, but a number beyond 2^53 would be silently rounded. */
export function checkSeed(value: number | null | undefined): string | null {
  if (value === null || value === undefined) return null;
  if (typeof value !== 'number' || !Number.isSafeInteger(value)) {
    return `Must be a whole number between ${Number.MIN_SAFE_INTEGER} and ${Number.MAX_SAFE_INTEGER}.`;
  }
  return null;
}

/** Server messages split into the ones for known fields and the rest, which stay visible as a general summary. */
export function splitServerErrors(
  e: ValidationError,
  known: readonly string[],
): { fields: Record<string, readonly string[]>; general: string[] } {
  const fields: Record<string, readonly string[]> = {};
  const general: string[] = [];
  for (const [field, messages] of Object.entries(e.errors)) {
    if (known.includes(field)) fields[field] = messages;
    else general.push(...messages.map((m) => `${field}: ${m}`));
  }
  return { fields, general };
}
