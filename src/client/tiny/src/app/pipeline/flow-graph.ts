import { NgTemplateOutlet } from '@angular/common';
import { ChangeDetectionStrategy, Component, computed, inject, signal } from '@angular/core';
import { intensity, maxAbs } from '../color';
import { sortedBars } from '../probabilities/probabilities';
import { STAGES } from '../stages';
import { ModelStore } from '../state/model.store';
import { rowView, tokenLabel } from '../tensor-view';
import { FlowDiagram } from './flow-diagram';
import { FlowMode, flowNetwork } from './flow-network';

export interface Cell {
  readonly label: string;
  readonly text: string;
  readonly value: number;
  readonly alpha: number;
}

export interface ValueLine {
  readonly name: string;
  /** The sign written before the line: "+" or "=" for additions. */
  readonly op: string;
  readonly cells: readonly Cell[];
}

interface Step {
  readonly stage: string;
  readonly title: string;
  readonly kind: string;
  readonly explain: string;
  readonly lines: readonly (readonly [name: string, op?: string])[];
}

const BEFORE_ATTENTION: readonly Step[] = [
  { stage: 'embeddings', title: 'Embeddings', kind: 'look up, then add value by value',
    explain: 'The row for this character in tok_emb plus the row for this position in pos_emb.',
    lines: [['tok_embedding'], ['pos_embedding', '+'], ['embedding_sum', '=']] },
  { stage: 'ln1', title: 'LayerNorm 1', kind: 'value by value, with a shared mean and variance',
    explain: 'Rescaled using the mean and variance of all values, then a learned gain and bias per value.',
    lines: [['block0.ln1']] },
];

const AFTER_ATTENTION: readonly Step[] = [
  { stage: 'attention', title: 'Join the heads', kind: 'side by side, then mixes all values',
    explain: 'The head outputs are placed side by side (concat), then multiplied by block0.attn.wo.',
    lines: [['block0.attn.concat'], ['block0.attn.out']] },
  { stage: 'resid1', title: 'Residual 1', kind: 'add value by value',
    explain: 'The attention output is added to the embedding sum from the first step.',
    lines: [['embedding_sum'], ['block0.attn.out', '+'], ['block0.resid1', '=']] },
  { stage: 'ln2', title: 'LayerNorm 2', kind: 'value by value, with a shared mean and variance',
    explain: 'The same kind of rescaling as LayerNorm 1, with its own gain and bias.',
    lines: [['block0.ln2']] },
  { stage: 'ffn', title: 'Feed-forward: expand', kind: 'mixes all values',
    explain: 'block0.ln2 times block0.ffn.w1, plus b1, gives a wider vector.',
    lines: [['block0.ffn.pre']] },
  { stage: 'ffn', title: 'Feed-forward: GELU', kind: 'each value on its own',
    explain: 'GELU keeps most positive values and pushes negative values towards zero.',
    lines: [['block0.ffn.act']] },
  { stage: 'ffn', title: 'Feed-forward: project back', kind: 'mixes all values',
    explain: 'The activations times block0.ffn.w2, plus b2, return to the model width.',
    lines: [['block0.ffn.out']] },
  { stage: 'resid2', title: 'Residual 2', kind: 'add value by value',
    explain: 'The feed-forward output is added to Residual 1.',
    lines: [['block0.resid1'], ['block0.ffn.out', '+'], ['block0.resid2', '=']] },
  { stage: 'ln3', title: 'LayerNorm 3', kind: 'value by value, with a shared mean and variance',
    explain: 'One last rescaling of Residual 2.',
    lines: [['ln_f']] },
  { stage: 'logits', title: 'Logits', kind: 'mixes all values',
    explain: 'One score per character: the dot product of ln_f with that character’s row in tok_emb.',
    lines: [['logits']] },
  { stage: 'probabilities', title: 'Probabilities', kind: 'all scores together',
    explain: 'Softmax turns the scores into probabilities that sum to 1.',
    lines: [['probabilities']] },
];

/**
 * Follows one character through every traced step to the next-character probabilities.
 * It only slices and formats the forward trace; it computes no model values.
 */
@Component({
  selector: 'app-flow-graph',
  imports: [FlowDiagram, NgTemplateOutlet],
  templateUrl: './flow-graph.html',
  styleUrl: './flow-graph.css',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class FlowGraph {
  protected readonly store = inject(ModelStore);
  protected readonly label = tokenLabel;
  private readonly replay = signal(0);
  /** Held here so it survives a new network. */
  protected readonly mode = signal<FlowMode>('weights');
  protected readonly modes: readonly (readonly [FlowMode, string])[] = [
    ['weights', 'Weights'], ['contributions', 'Contributions'],
  ];
  /** A new entry recreates the steps, which restarts their animation. */
  protected readonly runs = computed(() => [
    { forward: this.store.forward(), position: this.store.position(), replay: this.replay() },
  ]);

  /** For a selected Embeddings circle: hide what is off its path instead of fading it. */
  protected readonly prune = signal(false);
  protected readonly pruneOptions: readonly (readonly [boolean, string])[] = [[false, 'Fade others'], [true, 'Hide others']];
  /** Reported by the diagram: only then does the switch do anything. */
  protected readonly hasRoot = signal(false);

  protected choose(position: number): void {
    if (this.store.forwardUpdating()) return;
    this.store.selectPosition(position);
    this.replay.update((value) => value + 1);
  }

  protected openStage(id: string): void {
    this.store.selectStage(STAGES.findIndex((stage) => stage.id === id));
    document.querySelector('app-pipeline')?.scrollIntoView({ block: 'start' });
  }

  protected readonly network = computed(() => {
    const forward = this.store.forward();
    const model = this.store.model();
    const weights = this.store.weights();
    if (!forward || !model || !weights) return null;
    return flowNetwork(forward.trace, weights.tensors, this.store.position(), model.config.heads,
      forward.tokenTexts.map(tokenLabel), model.vocabulary.map(tokenLabel));
  });

  protected readonly view = computed(() => {
    const forward = this.store.forward();
    const model = this.store.model();
    if (!forward || !model) return null;
    const position = this.store.position();

    const cells = (name: string, row = position): Cell[] => {
      const tensor = forward.trace.find((t) => t.name === name);
      if (!tensor) return [];
      const { values, labels } = rowView(tensor, row, forward.tokenTexts, model.vocabulary);
      const scale = maxAbs(values);
      return values.map((value, i) => ({
        label: labels[i],
        value,
        text: name === 'probabilities' ? (value * 100).toFixed(1) + '%' : value.toFixed(2),
        alpha: 0.45 * intensity(value, scale),
      }));
    };
    const steps = (list: readonly Step[]) =>
      list.map((step) => ({
        ...step,
        lines: step.lines.map(([name, op = '']): ValueLine => ({ name, op, cells: cells(name) })),
      }));

    const heads = Array.from({ length: model.config.heads }, (_, head) => {
      const prefix = `block0.attn.head${head}.`;
      const scores = cells(prefix + 'scores');
      const weights = cells(prefix + 'weights');
      return {
        head,
        query: cells(prefix + 'q'),
        // The attention rows stop at the selected position, so later characters never appear.
        sources: forward.tokenTexts.slice(0, position + 1).map((text, i) => ({
          position: i,
          label: tokenLabel(text),
          key: cells(prefix + 'k', i),
          value: cells(prefix + 'v', i),
          score: scores[i]?.text ?? '–',
          weight: weights[i]?.value ?? 0,
        })),
        output: cells(prefix + 'output'),
      };
    });

    const probabilities = forward.trace.find((t) => t.name === 'probabilities');
    const winner = probabilities
      ? sortedBars(rowView(probabilities, position, forward.tokenTexts, model.vocabulary).values, model.vocabulary)[0]
      : null;

    return { before: steps(BEFORE_ATTENTION), heads, after: steps(AFTER_ATTENTION), winner };
  });
}
