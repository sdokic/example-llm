/** One stop on the way back from the loss to the embeddings. Names are the forward trace and parameter names of Llm.Core. */
export interface BackpropStage {
  readonly id: string;
  readonly title: string;
  /** What the gradients of this stage mean, in plain language. */
  readonly explain: string;
  /** Activation gradients (named like the forward trace) shown for this stage. */
  readonly gradients: readonly string[];
  /** Parameters whose gradients are produced at this stage. */
  readonly params: readonly string[];
}

/** The stages in the order backpropagation visits them: from the loss to the embeddings. */
export function backpropStages(heads: number): readonly BackpropStage[] {
  const perHead = (suffix: string) => Array.from({ length: heads }, (_, h) => `block0.attn.head${h}.${suffix}`);
  return [
    {
      id: 'loss',
      title: 'Loss, probabilities and logits',
      explain:
        'Backpropagation starts here. The loss is the mean of -log(probability of the target). The gradient of a probability says how much the loss changes if that probability changes. Combined with softmax, the gradient of a logit is simply (probability - target) divided by the number of positions: the model is pushed to raise the target logit and lower the others, and the mean over positions scales every gradient in the model.',
      gradients: ['probabilities', 'logits'],
      params: [],
    },
    {
      id: 'final',
      title: 'Final LayerNorm and output projection',
      explain:
        'The logits come from the final LayerNorm output multiplied by the token table (tied embeddings). So tok_emb receives gradient here, from the output side, and the gradient flows on into the normalized vector and through the LayerNorm. Its gain and bias gradients say how scaling or shifting the normalized values would change the loss.',
      gradients: ['ln_f', 'block0.resid2'],
      params: ['ln_f.gain', 'ln_f.bias', 'tok_emb'],
    },
    {
      id: 'resid2',
      title: 'Residual 2',
      explain:
        'Residual 2 is a sum, so its gradient is copied unchanged to both inputs: to the feed-forward output and, as a shortcut, to Residual 1.',
      gradients: ['block0.resid2', 'block0.ffn.out'],
      params: [],
    },
    {
      id: 'ffn',
      title: 'Feed-forward network',
      explain:
        'The gradient passes back through the second layer (w2, b2), the GELU, and the first layer (w1, b1). Each weight gradient is how much the loss would change per unit change of that weight, summed over all positions.',
      gradients: ['block0.ffn.out', 'block0.ffn.act', 'block0.ffn.pre'],
      params: ['block0.ffn.w2', 'block0.ffn.b2', 'block0.ffn.w1', 'block0.ffn.b1'],
    },
    {
      id: 'ln2',
      title: 'LayerNorm 2',
      explain:
        'The gradient of the feed-forward input is carried back through the second LayerNorm and then added to the shortcut gradient that skipped the feed-forward network.',
      gradients: ['block0.ln2'],
      params: ['block0.ln2.gain', 'block0.ln2.bias'],
    },
    {
      id: 'resid1',
      title: 'Residual 1',
      explain:
        'Residual 1 collects gradient from two paths: the shortcut straight from Residual 2, and the path through LayerNorm 2 and the feed-forward network. It is then copied to the attention output and to the block input.',
      gradients: ['block0.resid1', 'block0.attn.out'],
      params: [],
    },
    {
      id: 'attention',
      title: 'Attention: output projection and heads',
      explain:
        'The gradient passes back through the output projection (wo) and splits per head. Within a head it goes through the weighted sum of value vectors, the softmax, and the scaled dot product of queries and keys. Scores of future positions were masked, so their gradient is exactly zero. Q, K and V gradients then give the gradients of wq, wk and wv.',
      gradients: [
        'block0.attn.out',
        'block0.attn.concat',
        ...perHead('output'),
        ...perHead('weights'),
        ...perHead('masked_scores'),
        ...perHead('scores'),
        ...perHead('q'),
        ...perHead('k'),
        ...perHead('v'),
        'block0.attn.q',
        'block0.attn.k',
        'block0.attn.v',
      ],
      params: ['block0.attn.wo', 'block0.attn.wq', 'block0.attn.wk', 'block0.attn.wv'],
    },
    {
      id: 'ln1',
      title: 'LayerNorm 1',
      explain:
        'The gradients of Q, K and V all flow into the normalized input and are summed, then carried back through LayerNorm 1.',
      gradients: ['block0.ln1'],
      params: ['block0.ln1.gain', 'block0.ln1.bias'],
    },
    {
      id: 'embeddings',
      title: 'Embeddings',
      explain:
        'The block input is the sum of a token vector and a position vector, so both get the same gradient. The token table (tok_emb) adds it to the row of each input character; a character that appears twice gets both. tok_emb therefore collects gradient from both the input side (here) and the output side (the final projection).',
      gradients: ['embedding_sum', 'tok_embedding', 'pos_embedding'],
      params: ['tok_emb', 'pos_emb'],
    },
  ];
}
