import { backpropStages } from './stages';

describe('backpropStages', () => {
  it('lists the stages from the loss back to the embeddings', () => {
    const ids = backpropStages(2).map((s) => s.id);
    expect(ids[0]).toBe('loss');
    expect(ids[ids.length - 1]).toBe('embeddings');
    expect(ids).toEqual(['loss', 'final', 'resid2', 'ffn', 'ln2', 'resid1', 'attention', 'ln1', 'embeddings']);
  });

  it('explains every stage in words', () => {
    for (const s of backpropStages(2)) expect(s.explain.length).toBeGreaterThan(40);
  });

  it('names every head of the model in the attention stage', () => {
    const attention = backpropStages(2).find((s) => s.id === 'attention')!;
    for (const h of [0, 1]) {
      for (const kind of ['output', 'weights', 'scores', 'masked_scores', 'q', 'k', 'v']) {
        expect(attention.gradients).toContain(`block0.attn.head${h}.${kind}`);
      }
    }
    expect(attention.gradients).not.toContain('block0.attn.head2.q');
  });

  it('covers every differentiable forward value and every parameter of the model', () => {
    const all = backpropStages(2);
    const gradients = new Set(all.flatMap((s) => s.gradients));
    for (const name of [
      'probabilities', 'logits', 'ln_f', 'block0.resid2', 'block0.ffn.out', 'block0.ffn.act', 'block0.ffn.pre', 'block0.ln2',
      'block0.resid1', 'block0.attn.out', 'block0.attn.concat', 'block0.attn.q', 'block0.attn.k', 'block0.attn.v', 'block0.ln1',
      'embedding_sum', 'tok_embedding', 'pos_embedding',
    ]) {
      expect(gradients.has(name)).withContext(name).toBeTrue();
    }
    const params = new Set(all.flatMap((s) => s.params));
    for (const name of [
      'tok_emb', 'pos_emb', 'block0.ln1.gain', 'block0.ln1.bias', 'block0.attn.wq', 'block0.attn.wk', 'block0.attn.wv', 'block0.attn.wo',
      'block0.ln2.gain', 'block0.ln2.bias', 'block0.ffn.w1', 'block0.ffn.b1', 'block0.ffn.w2', 'block0.ffn.b2', 'ln_f.gain', 'ln_f.bias',
    ]) {
      expect(params.has(name)).withContext(name).toBeTrue();
    }
  });

  it('says that the mean over positions scales the output gradient and that tok_emb gets both uses', () => {
    const stages = backpropStages(2);
    expect(stages[0].explain).toContain('(probability - target)');
    expect(stages[0].explain).toContain('mean over positions');
    expect(stages.find((s) => s.id === 'embeddings')!.explain).toContain('both the input side');
  });
});
