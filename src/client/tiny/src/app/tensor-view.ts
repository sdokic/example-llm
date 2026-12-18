import { NamedTensor } from './api/models';

export interface RowView {
  readonly name: string;
  readonly values: readonly number[];
  readonly labels: readonly string[];
}

const ATTENTION_ROW = /\.(weights|scores|masked_scores)$/;

/** Display label for a token. A space is shown as a visible symbol. */
export function tokenLabel(text: string): string {
  return text === ' ' ? '␣' : text;
}

/**
 * Picks the row of a traced [positions x n] tensor that belongs to one position.
 * Attention rows only cover the positions up to and including the chosen one.
 * Slicing and labelling only; no model values are computed.
 */
export function rowView(
  tensor: NamedTensor,
  position: number,
  tokenTexts: readonly string[],
  vocabulary: readonly string[],
): RowView {
  const cols = tensor.shape.length > 1 ? tensor.shape[tensor.shape.length - 1] : tensor.values.length;
  const start = position * cols;
  let values = tensor.values.slice(start, start + cols);
  let labels: string[];
  if (ATTENTION_ROW.test(tensor.name)) {
    values = values.slice(0, position + 1);
    labels = tokenTexts.slice(0, position + 1).map(tokenLabel);
  } else if (cols === vocabulary.length) {
    labels = vocabulary.map(tokenLabel);
  } else {
    labels = values.map((_, i) => String(i));
  }
  return { name: tensor.name, values, labels };
}
