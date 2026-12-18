import { ForwardResponse, ModelInfo, NamedTensor } from '../api/models';
import { FORWARD, MODEL } from '../testing/fixtures';
import { TOUR_PROMPT, TOUR_STEPS, TourContext } from './tour-steps';

const t = (name: string, shape: number[], values: number[]): NamedTensor => ({ name, shape, values });

/** Fixture trace with the names the tour reads (hand-made numbers, not real model output). */
const FULL: ForwardResponse = {
  ...FORWARD,
  trace: [
    ...FORWARD.trace,
    t('block0.ln1', [2, 2], [0.11, 0.22, 0.33, 0.44]),
    t('block0.attn.q', [2, 2], [1, 2, 3, 4]),
    t('block0.attn.out', [2, 2], [0.5, 0.5, 0.25, 0.25]),
    t('block0.resid1', [2, 2], [0.7, 0.8, 0.9, 1]),
    t('block0.ffn.act', [2, 3], [0.1, 0.9, 0.2, 0.3, 0.4, 0.5]),
    t('logits', [2, 4], [1, 2, 3, 4, 9, 1, 1, 1]),
  ],
};

const ctx = (model: ModelInfo = MODEL, forward: ForwardResponse = FULL): TourContext => ({
  model,
  forward,
  position: forward.tokens.length - 1,
});

describe('tour steps', () => {
  it('has a bounded list, each step with a title, an anchor or none, and text', () => {
    expect(TOUR_STEPS.length).toBeGreaterThan(0);
    expect(TOUR_STEPS.length).toBeLessThanOrEqual(11);
    for (const step of TOUR_STEPS) {
      expect(step.title).toBeTruthy();
      expect(step.target).toBeTruthy();
      expect(step.text(ctx()).length).toBeGreaterThan(20);
    }
    expect(new Set(TOUR_STEPS.map((s) => s.id)).size).toBe(TOUR_STEPS.length);
    expect(TOUR_STEPS.filter((s) => s.anchor === null).length).toBe(1);
  });

  it('uses a prompt the model accepts', () => {
    expect(TOUR_PROMPT).toMatch(/^[a-z .]+$/);
  });

  const text = (id: string, c = ctx()) => TOUR_STEPS.find((s) => s.id === id)!.text(c);

  it('quotes real values from the trace for the last position', () => {
    expect(text('embeddings')).toContain('-0.200, -0.900');
    expect(text('ln1')).toContain('0.330, 0.440');
    expect(text('qkv')).toContain('3.000, 4.000');
    expect(text('attention')).toContain('0.750'); // the top weight of the last row
    expect(text('resid1')).toContain('-0.200');
    expect(text('resid1')).toContain('0.250');
    expect(text('resid1')).toContain('0.900');
    expect(text('ffn')).toContain('0.500');
    expect(text('logits')).toContain('9.000');
    expect(text('probabilities')).toContain('"a" 40.0%');
  });

  it('reads counts from the model info, not from the text', () => {
    const other: ModelInfo = {
      ...MODEL,
      totalParameters: 4321,
      config: { ...MODEL.config, heads: 5, headSize: 7, feedForward: 33, dModel: 9, vocabSize: 41, contextLength: 77 },
    };
    expect(text('tokens', ctx(other))).toContain('41 characters');
    expect(text('embeddings', ctx(other))).toContain('9 learned numbers');
    expect(text('embeddings', ctx(other))).toContain('77 positions');
    expect(text('qkv', ctx(other))).toContain('5 heads of 7 numbers');
    expect(text('attention', ctx(other))).toContain('other 4 heads have');
    expect(text('ffn', ctx(other))).toContain('expanded to 33');
    expect(text('logits', ctx(other))).toContain('41 scores');
    expect(text('finish', ctx(other))).toContain('4321 parameters');
  });

  it('still reads when the trace lacks a tensor', () => {
    const bare = ctx(MODEL, { ...FORWARD, trace: [] });
    for (const step of TOUR_STEPS) expect(step.text(bare)).toBeTruthy();
    expect(text('probabilities', bare)).not.toContain('NaN');
  });
});
