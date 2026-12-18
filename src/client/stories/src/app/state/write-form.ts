import { GenerateRequest, GenerationLimits, NumberLimit } from '../api/models';

/** The editable fields of the Write form. Numbers are kept as text so half-typed input can be reported. */
export interface WriteFields {
  prompt: string;
  temperature: string;
  topK: string;
  seed: string;
  maxTokens: string;
}

export type NumericField = 'temperature' | 'topK' | 'seed' | 'maxTokens';
export type FieldErrors = Partial<Record<keyof WriteFields, string>>;

/** Candidates per step the timeline can show (the most the stream reports). The step detail lists all of them. */
export const CANDIDATES_ON_WRITE = 20;

const fmt = (n: number) => n.toLocaleString('en-US');

/** Checks one number against the limit the API published. Returns an error text or null. */
export function checkNumber(label: string, text: string, limit: NumberLimit): string | null {
  const trimmed = text.trim();
  if (trimmed === '') return `${label} is required.`;
  const value = Number(trimmed);
  if (!Number.isFinite(value)) return `${label} must be a number.`;
  if (limit.integer && !Number.isSafeInteger(value)) return `${label} must be a whole number.`;
  if (limit.minExclusive ? value <= limit.min : value < limit.min) {
    return limit.minExclusive
      ? `${label} must be above ${fmt(limit.min)}.`
      : `${label} must be at least ${fmt(limit.min)}.`;
  }
  if (value > limit.max) return `${label} must be at most ${fmt(limit.max)}.`;
  return null;
}

/** Every invalid field, by name. An empty object means the form can be sent. */
export function validateFields(fields: WriteFields, limits: GenerationLimits): FieldErrors {
  const errors: FieldErrors = {};
  if (fields.prompt.length > limits.maxPromptChars) {
    errors.prompt = `The prompt has ${fmt(fields.prompt.length)} characters; the limit is ${fmt(limits.maxPromptChars)}.`;
  }
  const checks: [NumericField, string][] = [
    ['temperature', 'Temperature'],
    ['topK', 'Top-k'],
    ['seed', 'Seed'],
    ['maxTokens', 'Max tokens'],
  ];
  for (const [field, label] of checks) {
    const message = checkNumber(label, fields[field], limits[field]);
    if (message) errors[field] = message;
  }
  return errors;
}

/** The defaults from the API as form text. A limit without a default falls back to its minimum. */
export function defaultFields(limits: GenerationLimits, prompt = ''): WriteFields {
  const text = (l: NumberLimit) => String(l.default ?? l.min);
  return {
    prompt,
    temperature: text(limits.temperature),
    topK: text(limits.topK),
    seed: text(limits.seed),
    maxTokens: text(limits.maxTokens),
  };
}

/** Builds the request. Call only when `validateFields` found no errors. */
export function toRequest(fields: WriteFields): GenerateRequest {
  return {
    prompt: fields.prompt,
    temperature: Number(fields.temperature),
    topK: Number(fields.topK),
    seed: Number(fields.seed),
    maxTokens: Number(fields.maxTokens),
    candidates: CANDIDATES_ON_WRITE,
  };
}

/** Maps the field names of a 400 response (any casing) to form fields; unknown names go under `form`. */
export function mapServerErrors(errors: Record<string, string[]>): { fields: FieldErrors; other: string[] } {
  const fields: FieldErrors = {};
  const other: string[] = [];
  const names: (keyof WriteFields)[] = ['prompt', 'temperature', 'topK', 'seed', 'maxTokens'];
  for (const [key, messages] of Object.entries(errors)) {
    const field = names.find((n) => n.toLowerCase() === key.toLowerCase());
    if (field) fields[field] = messages.join(' ');
    else other.push(...messages);
  }
  return { fields, other };
}
