import { ChangeDetectionStrategy, Component, ElementRef, computed, inject, linkedSignal, output } from '@angular/core';
import { EmbeddingPanel } from '../embedding/embedding-panel';
import { FfnActPanel } from '../ffn/ffn-act-panel';
import { FfnOutPanel } from '../ffn/ffn-out-panel';
import { FfnPrePanel } from '../ffn/ffn-pre-panel';
import type { LayerNormOutput } from '../layer-norm/layer-norm-panel';
import { LayerNormPanel } from '../layer-norm/layer-norm-panel';
import { LogitPanel } from '../logits/logit-panel';
import { SoftmaxPanel } from '../softmax/softmax-panel';
import { ModelStore } from '../state/model.store';
import { STAGES } from '../stages';
import { RowView, rowView, tokenLabel } from '../tensor-view';
import { TensorRow } from './tensor-row';
import { formatValue } from '../color';
import { AttentionJump, ProjectionTensor } from '../attention/attention-jump';

/** block0.ln2, embedding_sum, block0.ffn.out and logits are also inputs of another stage, where they stay plain. */
const SELECTABLE_ONLY_ON: Readonly<Record<string, string>> = {
  'block0.ln2': 'ln2',
  embedding_sum: 'embeddings',
  'block0.ffn.out': 'ffn',
  logits: 'logits',
  ln_f: 'ln3',
};

@Component({
  selector: 'app-pipeline',
  imports: [
    EmbeddingPanel, FfnActPanel, FfnOutPanel, FfnPrePanel, LayerNormPanel, LogitPanel, SoftmaxPanel, TensorRow,
  ],
  host: { '(document:keydown.escape)': 'closePanels()' },
  templateUrl: './pipeline.html',
  styleUrl: './pipeline.css',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class Pipeline {
  protected readonly store = inject(ModelStore);
  private readonly attentionJump = inject(AttentionJump);
  protected readonly stages = STAGES;
  protected readonly label = tokenLabel;
  protected readonly format = formatValue;

  /** The user went to the Attention stage (its button, Back or Next). The page opens the heatmaps. */
  readonly attentionChosen = output<void>();

  private readonly host = inject<ElementRef<HTMLElement>>(ElementRef);
  private readonly selectableRows = new Set([
    'block0.ln1', 'block0.ln2', 'ln_f', 'probabilities', 'block0.ffn.pre',
    'block0.ffn.act', 'embedding_sum', 'block0.ffn.out', 'logits',
  ]);
  protected readonly selection = linkedSignal({
    source: () => [this.store.stage().id, this.store.text(), this.store.forward()],
    computation: (): { row: string; index: number } | null => null,
  });
  readonly calculationOpen = computed(() => this.selection() !== null);
  private origin: HTMLButtonElement | null = null;
  protected readonly selectionLabel = computed(() => {
    const selected = this.selection();
    if (!selected) return '';
    const token = selected.row === 'logits' || selected.row === 'probabilities';
    const index = token
      ? `token ${this.label(this.store.model()?.vocabulary[selected.index] ?? '')} (ID ${selected.index})`
      : `${selected.row === 'block0.ffn.pre' || selected.row === 'block0.ffn.act' ? 'neuron' : 'dimension'} ${selected.index}`;
    return `${selected.row}, ${index}, position ${this.store.position()}`;
  });

  protected selectable(row: string): boolean {
    // Some rows appear on two stages. They are selectable only on the stage that produces them.
    const stage = SELECTABLE_ONLY_ON[row];
    return this.selectableRows.has(row) && (stage === undefined || this.store.stage().id === stage);
  }

  /** The LayerNorm output this row explains on the current stage, or null. */
  protected layerNorm(row: string): LayerNormOutput | null {
    return (row === 'block0.ln1' || row === 'block0.ln2' || row === 'ln_f') && this.selectable(row) ? row : null;
  }

  protected selectedIn(row: string): number | null {
    const selected = this.selection();
    return selected?.row === row ? selected.index : null;
  }

  protected toggle(row: string, index: number): void {
    if (this.projectionLink(row)) {
      this.attentionJump.request.set({ tensor: row, dimension: index });
      this.attentionChosen.emit();
      return;
    }
    if (!this.selectable(row)) return;
    this.origin = Array.from(this.host.nativeElement.querySelectorAll<HTMLButtonElement>('button.cell'))
      .find((button) => button.getAttribute('aria-label')?.startsWith(row + ' ') &&
        button.dataset['index'] === String(index)) ?? null;
    this.selection.update((selected) => selected?.row === row && selected.index === index
      ? null : { row, index });
  }

  protected projectionLink(row: string): row is ProjectionTensor {
    return this.store.stage().id === 'attention' &&
      (row === 'block0.attn.concat' || row === 'block0.attn.out' ||
        row === 'block0.attn.head0.weights' || row === 'block0.attn.head1.weights');
  }

  protected jumpHint(row: string): string {
    if (row === 'block0.attn.concat') return 'to see it in the concatenated vector of the worked example.';
    if (row === 'block0.attn.out') return 'to jump to its output and terms in the projection example.';
    return 'to jump to its softmax calculation in the worked example.';
  }

  protected closePanels(): void {
    if (!this.selection() || this.host.nativeElement.closest('[hidden]')) return;
    this.selection.set(null);
    if (this.origin?.isConnected) this.origin.focus();
    this.origin = null;
  }

  protected chooseStage(index: number): void {
    this.store.selectStage(index);
    if (this.store.stage().id === 'attention') this.attentionChosen.emit();
  }

  /** Rows of the current stage for the chosen position. */
  protected readonly rows = computed<RowView[]>(() => {
    const fwd = this.store.forward();
    const model = this.store.model();
    if (!fwd || !model) return [];
    const position = this.store.position();
    return this.store
      .stage()
      .trace.map((name) => fwd.trace.find((t) => t.name === name))
      .filter((t) => t !== undefined)
      .map((t) => rowView(t, position, fwd.tokenTexts, model.vocabulary));
  });
}
