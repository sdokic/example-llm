import { TokenKind } from '../api/models';

/** Layout only: shows every space as a visible dot, so a leading space is not a blank gap. */
export function visibleSpaces(display: string): string {
  return display.replaceAll(' ', '·');
}

/** Bytes as upper-case hex pairs, for example "E2 80 99". */
export function hex(bytes: readonly number[]): string {
  return bytes.map((b) => b.toString(16).toUpperCase().padStart(2, '0')).join(' ');
}

/** True when the bytes are not a complete UTF-8 text, so the token is only part of a character. */
export function isPartial(bytes: readonly number[]): boolean {
  try {
    new TextDecoder('utf-8', { fatal: true }).decode(new Uint8Array(bytes));
    return false;
  } catch {
    return true;
  }
}

export function kindLabel(kind: TokenKind): string {
  switch (kind) {
    case 'byte':
      return 'Base byte';
    case 'merge':
      return 'Learned merge';
    case 'end':
      return 'End-of-story token';
  }
}
