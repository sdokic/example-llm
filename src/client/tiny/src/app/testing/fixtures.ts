import { BackwardResponse, Capabilities, ForwardResponse, ModelInfo, NamedTensor, WeightsResponse } from '../api/models';

/** Small hand-made sample (NOT real model output) with the real tensor names. Two tokens, vocabulary of 4. */
export const VOCAB = ['a', 'b', ' ', '.'];

const limit = (min: number, max: number, integer: boolean, def: number | null, minExclusive = false) => ({
  min, max, integer, minExclusive, default: def,
});

/** Same limits as the real API (RequestLimits.cs) for a vocabulary of 4. */
export const CAPABILITIES: Capabilities = {
  generation: {
    temperature: limit(0, 2, false, 1),
    topK: limit(1, 4, true, null),
    steps: limit(1, 64, true, 16),
    defaultSeed: 0,
  },
  training: {
    steps: limit(1, 20000, true, 6000),
    learningRate: limit(0, 1, false, 0.01, true),
    batchSize: limit(1, 64, true, 16),
    anyStartFraction: limit(0, 1, false, 0.8),
    reportEvery: limit(10, 1000, true, 50),
    defaultSeed: 42,
  },
  experiment: { maxModifications: 8 },
  backward: { minTextLength: 2, maxTextLength: 5, step: limit(-1, 1, false, -0.001), stepNonZero: true },
};

export const MODEL: ModelInfo = {
  config: { vocabSize: 4, dModel: 2, contextLength: 4, heads: 1, headSize: 2, feedForward: 3 },
  vocabulary: VOCAB,
  parameters: [
    { name: 'tok_emb', shape: [4, 2], count: 8 },
    { name: 'ln_f.gain', shape: [2], count: 2 },
  ],
  totalParameters: 10,
  weightsNote: 'Sample weights note.',
  capabilities: CAPABILITIES,
};

export const WEIGHTS: WeightsResponse = {
  tensors: [
    { name: 'tok_emb', shape: [4, 2], values: [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8] },
    { name: 'ln_f.gain', shape: [2], values: [1, 1] },
  ],
};

function t(name: string, shape: number[], values: number[]): NamedTensor {
  return { name, shape, values };
}

export const FORWARD: ForwardResponse = {
  tokens: [0, 1],
  tokenTexts: ['a', 'b'],
  trace: [
    t('tok_embedding', [2, 2], [0.1, -0.2, 0.3, -0.4]),
    t('pos_embedding', [2, 2], [0.5, 0.5, -0.5, -0.5]),
    t('embedding_sum', [2, 2], [0.6, 0.3, -0.2, -0.9]),
    // The 7.777 above the diagonal is a finite value the real API also sends for scores; the UI must hide it.
    t('block0.attn.head0.q', [2, 2], [1, 2, 0.5, -1]),
    t('block0.attn.head0.k', [2, 2], [0.5, 0.25, 3, -1]),
    t('block0.attn.head0.scores', [2, 2], [0.5, 7.777, -0.25, 0.75]),
    t('block0.attn.head0.masked_scores', [2, 2], [0.5, -1e9, -0.25, 0.75]),
    t('block0.attn.head0.weights', [2, 2], [1, 0, 0.25, 0.75]),
    t('probabilities', [2, 4], [0.1, 0.2, 0.3, 0.4, 0.4, 0.3, 0.2, 0.1]),
  ],
};

/** The modified side of an experiment: same trace as FORWARD, other probabilities (sample, not real model output). */
export const MODIFIED: ForwardResponse = {
  ...FORWARD,
  trace: FORWARD.trace.map((x) =>
    x.name === 'probabilities'
      ? { ...x, values: [0.4, 0.3, 0.2, 0.1, 0.1, 0.2, 0.3, 0.4] }
      : x,
  ),
};

export const EXPERIMENT = { baseline: FORWARD, modified: MODIFIED };

/**
 * Sample (NOT real model output) for a window of 3 characters: "ab " has two positions. Gradients are hand-made with the real names:
 * the output stage, one attention tensor, the embeddings and the two parameters of WEIGHTS.
 */
export const BACKWARD: BackwardResponse = {
  tokens: [0, 1, 2],
  tokenTexts: ['a', 'b', ' '],
  targets: [1, 2],
  positions: [
    { position: 0, prefix: 'a', target: 1, targetText: 'b', targetProbability: 0.2, loss: 1.609, targetIndicator: [0, 1, 0, 0] },
    { position: 1, prefix: 'ab', target: 2, targetText: ' ', targetProbability: 0.2, loss: 1.609, targetIndicator: [0, 0, 1, 0] },
  ],
  meanLoss: 1.609,
  forward: FORWARD,
  activationGradients: [
    t('tok_embedding', [2, 2], [0.01, -0.02, 0.03, -0.04]),
    t('pos_embedding', [2, 2], [0.01, -0.02, 0.03, -0.04]),
    t('embedding_sum', [2, 2], [0.01, -0.02, 0.03, -0.04]),
    t('block0.attn.head0.weights', [2, 2], [0.1, 0, -0.2, 0.05]),
    t('probabilities', [2, 4], [0, -2.5, 0, 0, 0, 0, -2.5, 0]),
    t('logits', [2, 4], [0.05, -0.4, 0.15, 0.2, 0.2, 0.15, -0.4, 0.05]),
  ],
  parameterGradients: [
    t('tok_emb', [4, 2], [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, 0]),
    t('ln_f.gain', [2], [-0.05, 0.05]),
  ],
  nudge: null,
};

export const NUDGE = {
  tensor: 'tok_emb',
  index: 1,
  step: -0.001,
  oldValue: -0.2,
  newValue: -0.201,
  actualDelta: -0.001,
  gradient: -0.2,
  lossBefore: 1.609,
  lossAfter: 1.6092,
  predictedChange: 0.0002,
  actualChange: 0.00020001,
};
