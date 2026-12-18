import { ForwardResponse, ModelInfo, NamedTensor } from '../api/models';
import { formatValue } from '../color';
import { formatProbability, sortedBars } from '../probabilities/probabilities';
import { rowView, tokenLabel } from '../tensor-view';

/** The fixed prompt of the tour. It ends in a space so the model has a next character to predict. */
export const TOUR_PROMPT = 'the cat ';

/** What a step may read: the model info and the forward trace for the tour prompt. Nothing here is recomputed. */
export interface TourContext {
  readonly model: ModelInfo;
  readonly forward: ForwardResponse;
  /** The position the tour explains: the last token. */
  readonly position: number;
}

export interface TourStep {
  readonly id: string;
  readonly title: string;
  /** Value of the `data-tour` attribute of the element to highlight, or null for a step without a target. */
  readonly anchor: string | null;
  /** Name of the target for screen readers and for the "could not be shown" message. */
  readonly target: string;
  /** Pipeline stage (id in stages.ts) to select first, or null. */
  readonly stage: string | null;
  /** Collapsed panel the target lives in, which the tour opens. */
  readonly panel: 'attention' | null;
  readonly text: (ctx: TourContext) => string;
}

function tensor(ctx: TourContext, name: string): NamedTensor | undefined {
  return ctx.forward.trace.find((t) => t.name === name);
}

/** The traced row of one tensor for the tour position (slicing only), or null when the trace does not have it. */
function row(ctx: TourContext, name: string) {
  const t = tensor(ctx, name);
  return t ? rowView(t, ctx.position, ctx.forward.tokenTexts, ctx.model.vocabulary) : null;
}

/** The first few values of a row, formatted like the rest of the app, or '' when the row is missing. */
function firstValues(ctx: TourContext, name: string, count = 3): string {
  const r = row(ctx, name);
  if (!r || r.values.length === 0) return '';
  const shown = r.values.slice(0, count).map(formatValue).join(', ');
  return r.values.length > count ? `${shown}, ...` : shown;
}

/** Index of the largest value (picking one from received numbers, not computing). */
function largest(values: readonly number[]): number {
  let best = 0;
  for (let i = 1; i < values.length; i++) if (values[i] > values[best]) best = i;
  return best;
}

const TOP_COUNT = 3;

export const TOUR_STEPS: readonly TourStep[] = [
  {
    id: 'tokens',
    title: 'Text becomes tokens',
    anchor: 'tokens',
    target: 'the token strip',
    stage: 'tokens',
    panel: null,
    text: (ctx) => {
      const { forward: f, model } = ctx;
      return (
        `The model reads single characters. "${f.tokenTexts.join('')}" becomes ${f.tokens.length} tokens, ` +
        `each an id from a vocabulary of ${model.config.vocabSize} characters: ${f.tokens.join(', ')}. ` +
        `The model never sees words, only these ids, and it predicts what follows the last one.`
      );
    },
  },
  {
    id: 'embeddings',
    title: 'Each token becomes a vector',
    anchor: 'pipeline-stage',
    target: 'the Embeddings stage of the pipeline',
    stage: 'embeddings',
    panel: null,
    text: (ctx) => {
      const { config } = ctx.model;
      const sum = firstValues(ctx, 'embedding_sum');
      return (
        `A token id selects one row of a table of ${config.dModel} learned numbers, and its position selects a row ` +
        `of a second learned table (up to ${config.contextLength} positions). The two vectors are added` +
        (sum ? `; for the last token the sum starts ${sum}.` : '.') +
        ` The token table is reused at the very end to score the output (tied embeddings).`
      );
    },
  },
  {
    id: 'ln1',
    title: 'LayerNorm keeps numbers in range',
    anchor: 'pipeline-stage',
    target: 'the LayerNorm 1 stage of the pipeline',
    stage: 'ln1',
    panel: null,
    text: (ctx) => {
      const out = firstValues(ctx, 'block0.ln1');
      return (
        `Before attention the vector is normalized to mean 0 and unit variance, then scaled and shifted by learned ` +
        `values (LayerNorm before the block, "pre-LayerNorm")` +
        (out ? `. The normalized vector starts ${out}.` : '.')
      );
    },
  },
  {
    id: 'qkv',
    title: 'Query, key and value',
    anchor: 'pipeline-stage',
    target: 'the Attention stage of the pipeline',
    stage: 'attention',
    panel: null,
    text: (ctx) => {
      const { config } = ctx.model;
      const q = firstValues(ctx, 'block0.attn.q');
      return (
        `The vector is projected three ways: a query (what am I looking for), a key (what do I offer) and a value ` +
        `(what I hand over). They are split between ${config.heads} heads of ${config.headSize} numbers each` +
        (q ? `. For the last token the query starts ${q}.` : '.')
      );
    },
  },
  {
    id: 'attention',
    title: 'Attention looks back',
    anchor: 'attention-head-0',
    target: 'the attention grid for head 0',
    stage: null,
    panel: 'attention',
    text: (ctx) => {
      const { heads } = ctx.model.config;
      const others =
        heads > 1 ? ` The other ${heads - 1} head${heads > 2 ? 's have' : ' has'} weights of their own.` : '';
      const r = row(ctx, 'block0.attn.head0.weights');
      if (!r || r.values.length === 0) {
        return 'Each head compares the last token with itself and the tokens before it, then mixes their values.' + others;
      }
      const top = largest(r.values);
      return (
        `The last token compares itself with the ${r.values.length} tokens up to and including itself; it cannot look ` +
        `ahead. Head 0 gives the most weight, ${formatValue(r.values[top])}, to "${r.labels[top]}" at position ` +
        `${top}. The weights add up to 1.` +
        others
      );
    },
  },
  {
    id: 'resid1',
    title: 'Adding attention back',
    anchor: 'pipeline-stage',
    target: 'the Residual 1 stage of the pipeline',
    stage: 'resid1',
    panel: null,
    text: (ctx) => {
      const a = row(ctx, 'embedding_sum')?.values[0];
      const b = row(ctx, 'block0.attn.out')?.values[0];
      const c = row(ctx, 'block0.resid1')?.values[0];
      const example =
        a !== undefined && b !== undefined && c !== undefined
          ? ` In dimension 0: ${formatValue(a)} (input) and ${formatValue(b)} (attention output) give ${formatValue(c)}.`
          : '';
      return (
        'The attention output is added to the vector that entered the block, so nothing the block does can erase ' +
        'what was already known (a residual connection).' +
        example
      );
    },
  },
  {
    id: 'ffn',
    title: 'The feed-forward layer',
    anchor: 'pipeline-stage',
    target: 'the Feed-forward stage of the pipeline',
    stage: 'ffn',
    panel: null,
    text: (ctx) => {
      const { config } = ctx.model;
      const act = row(ctx, 'block0.ffn.act');
      const peak =
        act && act.values.length > 0
          ? ` After the activation the strongest of the ${act.values.length} hidden values is ${formatValue(act.values[largest(act.values)])}.`
          : '';
      return (
        `Each position is then processed on its own: the ${config.dModel} numbers are expanded to ${config.feedForward}, ` +
        `passed through the GELU activation and projected back to ${config.dModel}.` +
        peak
      );
    },
  },
  {
    id: 'ln3',
    title: 'One last normalization',
    anchor: 'pipeline-stage',
    target: 'the LayerNorm 3 stage of the pipeline',
    stage: 'ln3',
    panel: null,
    text: () =>
      'The vector after the second residual is rescaled one last time (ln_f), like LayerNorm 1 and 2, ' +
      'so that its scale does not decide the scores.',
  },
  {
    id: 'logits',
    title: 'Scores for every character',
    anchor: 'pipeline-stage',
    target: 'the Logits stage of the pipeline',
    stage: 'logits',
    panel: null,
    text: (ctx) => {
      const { config, vocabulary } = ctx.model;
      const r = row(ctx, 'logits');
      let best = '';
      if (r && r.values.length > 0) {
        const i = largest(r.values);
        best = ` The highest score, ${formatValue(r.values[i])}, belongs to "${tokenLabel(vocabulary[i] ?? String(i))}".`;
      }
      return (
        `The normalized vector is compared with every row of the token table (the same table the ` +
        `input used). That gives ${config.vocabSize} scores, one per character, called logits.` +
        best
      );
    },
  },
  {
    id: 'probabilities',
    title: 'Scores become probabilities',
    anchor: 'probabilities',
    target: 'the next-token probability bars',
    stage: null,
    panel: null,
    text: (ctx) => {
      const t = tensor(ctx, 'probabilities');
      const n = ctx.model.vocabulary.length;
      if (!t || n === 0) return 'Softmax turns the scores into probabilities that sum to 1.';
      const start = ctx.position * n;
      const top = sortedBars(t.values.slice(start, start + n), ctx.model.vocabulary)
        .slice(0, TOP_COUNT)
        .map((b) => `"${b.label}" ${formatProbability(b.probability)}`)
        .join(', ');
      return (
        `Softmax turns the scores into probabilities that sum to 1. The most likely next characters are ${top}. ` +
        `Generation picks the next character from these.`
      );
    },
  },
  {
    id: 'finish',
    title: 'A tiny model on a toy grammar',
    anchor: null,
    target: 'the whole page',
    stage: null,
    panel: null,
    text: (ctx) =>
      `This model has only ${ctx.model.totalParameters} parameters and was trained on a small toy grammar, so its ` +
      `output is plausible only in that narrow domain. Now try changing things yourself: Experiments, Generate or Training.`,
  },
];
