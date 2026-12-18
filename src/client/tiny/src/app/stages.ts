/** Pipeline stages. `trace` and `params` are stable tensor names from Llm.Core. */
export interface Stage {
   readonly id: string;
   readonly title: string;
   readonly explain: string;
   readonly trace: readonly string[];
   readonly params: readonly string[];
   /** Tensors produced here; reused inputs keep their normal styling. */
   readonly outputs: readonly string[];
   /** Operand and result labels, in trace order, for a residual addition. */
   readonly addition?: readonly [string, string, string];
}

export const STAGES: readonly Stage[] = [
   {
      id: 'tokens',
      outputs: [],
      title: 'Tokens',
      explain: 'The text is cut into single characters, and each character becomes a token id.',
      trace: [],
      params: [],
   },
   {
      id: 'embeddings',
      outputs: ['embedding_sum'],
      title: 'Embeddings',
      explain:
         'Each token id looks up a vector in the token table, and each position looks up a vector in the position table. The two are added.',
      trace: ['tok_embedding', 'pos_embedding', 'embedding_sum'],
      params: ['tok_emb', 'pos_emb'],
   },
   {
      id: 'ln1',
      outputs: ['block0.ln1'],
      title: 'LayerNorm 1',
      explain:
         'Transform embedding_sum vector so that it has mean μ = 0 and variance σ² = 1, then apply a learned gain γ and bias β.',
      trace: ['embedding_sum', 'block0.ln1'],
      params: ['block0.ln1.gain', 'block0.ln1.bias'],
   },
   {
      id: 'attention',
      outputs: ['block0.attn.head0.weights', 'block0.attn.head1.weights', 'block0.attn.concat', 'block0.attn.out'],
      title: 'Attention',
      explain:
         'Each head compares selected position with earlier positions and mixes their value vectors. The first rows are the attention weights of the chosen position, then the combined output.',
      trace: [
         'block0.attn.head0.weights',
         'block0.attn.head1.weights',
         'block0.attn.concat',
         'block0.attn.out',
      ],
      params: ['block0.attn.wq', 'block0.attn.wk', 'block0.attn.wv', 'block0.attn.wo'],
   },
   {
      id: 'resid1',
      outputs: ['block0.resid1'],
      title: 'Residual 1',
      explain: 'The attention output is added back to the vector that entered the block.',
      trace: ['embedding_sum', 'block0.attn.out', 'block0.resid1'],
      addition: ['Block input (token + position embedding)', 'Attention output', 'Sum (Residual 1)'],
      params: [],
   },
   {
      id: 'ln2',
      outputs: ['block0.ln2'],
      title: 'LayerNorm 2',
      explain: 'Another normalization before the feed-forward network.',
      trace: ['block0.resid1', 'block0.ln2'],
      params: ['block0.ln2.gain', 'block0.ln2.bias'],
   },
   {
      id: 'ffn',
      outputs: ['block0.ffn.pre', 'block0.ffn.act', 'block0.ffn.out'],
      title: 'Feed-forward',
      explain: 'The feed-forward network expands the eight-dimensional representation to 20 dimensions, applies GELU, and compresses it back to eight dimensions.',
      trace: ['block0.ln2', 'block0.ffn.pre', 'block0.ffn.act', 'block0.ffn.out'],
      params: ['block0.ffn.w1', 'block0.ffn.b1', 'block0.ffn.w2', 'block0.ffn.b2'],
   },
   {
      id: 'resid2',
      outputs: ['block0.resid2'],
      title: 'Residual 2',
      explain: 'The feed-forward output is added back to the first residual vector.',
      trace: ['block0.resid1', 'block0.ffn.out', 'block0.resid2'],
      addition: ['First residual vector', 'Feed-forward output', 'Sum (Residual 2)'],
      params: [],
   },
   {
      id: 'ln3',
      outputs: ['ln_f'],
      title: 'LayerNorm 3',
      explain:
         'The Residual 2 output (block0.resid2) is normalized one last time (ln_f): mean μ = 0 and variance σ² = 1, then a learned gain γ and bias β.',
      trace: ['block0.resid2', 'ln_f'],
      params: ['ln_f.gain', 'ln_f.bias'],
   },
   {
      id: 'logits',
      outputs: ['logits'],
      title: 'Logits',
      explain:
         'The dot product of the normalized vector (ln_f) with each token embedding gives one score (logit) per token: a higher score means a more likely next token. The same embedding table (tok_emb) is used for the input and the output.',
      trace: ['ln_f', 'logits'],
      params: ['tok_emb'],
   },
   {
      id: 'probabilities',
      outputs: ['probabilities'],
      title: 'Probabilities',
      explain: 'Softmax turns the scores into probabilities that sum to 1. The next token is chosen from Probability results.',
      trace: ['logits', 'probabilities'],
      params: [],
   },
   {
      id: 'final',
      outputs: [],
      title: 'Flow Graph',
      explain: 'The whole path of one character, from its embeddings to the next-character probabilities.',
      trace: [],
      params: [],
   },
];
