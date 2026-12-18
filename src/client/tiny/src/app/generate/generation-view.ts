/**
 * Display helpers for a generation run. The model reads one character per token, so token positions and
 * character positions are the same here. Keep that assumption in this file only.
 */

export interface ContextSegments {
  /** Text before the window: it was not in the model's view for the latest token. */
  readonly outside: string;
  /** The text the model read to produce the latest token. */
  readonly window: string;
  /** The latest token itself. It was the model's output, not part of its own input. */
  readonly latest: string;
}

/**
 * Splits the prompt plus continuation for the latest received step. The input for that step ends just before
 * the token it produced: it is the prompt plus the earlier tokens, starting at the server's `contextStart`.
 */
export function contextSegments(prompt: string, continuation: string, contextStart: number): ContextSegments | null {
  if (continuation.length === 0) return null;
  const full = prompt + continuation;
  const end = full.length - 1;
  const start = Math.min(Math.max(contextStart, 0), end);
  return { outside: full.slice(0, start), window: full.slice(start, end), latest: full.slice(end) };
}

export interface ReusePlan {
  /** The text that would become the shared input. */
  readonly text: string;
  /** How many characters at the start of the result do not fit and are left out. */
  readonly omitted: number;
}

/** The text Use as prompt would apply: all of it if it fits, otherwise the last `limit` characters. */
export function reusePlan(full: string, limit: number): ReusePlan {
  const omitted = Math.max(0, full.length - limit);
  return { text: full.slice(omitted), omitted };
}
