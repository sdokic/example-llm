import { FORWARD, VOCAB } from './testing/fixtures';
import { rowView, tokenLabel } from './tensor-view';

const find = (name: string) => FORWARD.trace.find((t) => t.name === name)!;

describe('tensor-view', () => {
  it('shows a space as a visible symbol', () => {
    expect(tokenLabel(' ')).not.toBe(' ');
    expect(tokenLabel('a')).toBe('a');
  });

  it('picks the row of the chosen position', () => {
    const row = rowView(find('embedding_sum'), 1, FORWARD.tokenTexts, VOCAB);
    expect(row.values).toEqual([-0.2, -0.9]);
    expect(row.labels).toEqual(['0', '1']);
  });

  it('cuts attention rows to the positions up to the chosen one and labels them with tokens', () => {
    const first = rowView(find('block0.attn.head0.weights'), 0, FORWARD.tokenTexts, VOCAB);
    expect(first.values).toEqual([1]);
    const second = rowView(find('block0.attn.head0.weights'), 1, FORWARD.tokenTexts, VOCAB);
    expect(second.values).toEqual([0.25, 0.75]);
    expect(second.labels).toEqual(['a', 'b']);
  });

  it('labels vocabulary-sized rows with the vocabulary', () => {
    const row = rowView(find('probabilities'), 0, FORWARD.tokenTexts, VOCAB);
    expect(row.values.length).toBe(VOCAB.length);
    expect(row.labels[0]).toBe('a');
  });
});
