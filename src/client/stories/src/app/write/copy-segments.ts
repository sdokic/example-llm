import { CopiedRange } from '../api/models';

export interface Segment {
  text: string;
  copied: boolean;
}

/**
 * Cuts `text` into pieces, marking the ones inside a copied range. `ranges` are in UTF-16 code units of the text that
 * was checked; `offset` is where `text` starts inside that checked text (for the story after the prompt). Strings are
 * indexed the same way here, so nothing is converted. Ranges outside the text are ignored, partly outside are clipped.
 */
export function segmentsFor(text: string, ranges: readonly CopiedRange[], offset = 0): Segment[] {
  const out: Segment[] = [];
  let at = 0;
  for (const range of ranges) {
    const start = Math.max(range.start - offset, 0);
    const end = Math.min(range.start + range.length - offset, text.length);
    if (end <= start || start < at) continue;
    if (start > at) out.push({ text: text.slice(at, start), copied: false });
    out.push({ text: text.slice(start, end), copied: true });
    at = end;
  }
  if (at < text.length) out.push({ text: text.slice(at), copied: false });
  return out;
}
