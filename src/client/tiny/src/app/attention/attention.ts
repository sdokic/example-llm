import {
  ChangeDetectionStrategy,
  Component,
  ViewContainerRef,
  computed,
  effect,
  inject,
  signal,
  viewChild,
} from '@angular/core';
import { NamedTensor } from '../api/models';
import { ModelStore } from '../state/model.store';
import { tokenLabel } from '../tensor-view';
import { AttentionExamplePanel } from './attention-example-panel';
import { AttentionGrid } from './attention-grid';
import { AttentionMode, rowSummary } from './grid-math';
import { ScoreExplanation, explainScore } from './score-explanation';
import { ScoreExplanationPanel } from './score-explanation-panel';

/** The cell whose score is explained. */
interface SelectedCell {
  readonly head: number;
  readonly row: number;
  readonly col: number;
}

/** Which step from score to weight the tables show. Independent of the heatmaps' mode. */
type TableStage = 'raw' | 'masked' | 'softmax';

const TABLE_STAGES = [
  {
    id: 'raw',
    title: 'Raw scores',
    tensor: 'scores',
    hint: 'The scaled scores (Q · K, divided by the square root of the head size), before anything is hidden.',
  },
  {
    id: 'masked',
    title: 'Causal mask',
    tensor: 'masked_scores',
    hint: 'Scores for later characters are replaced by −∞, so they cannot get any weight.',
  },
  {
    id: 'softmax',
    title: 'Softmax',
    tensor: 'weights',
    hint: 'Softmax turns each row into weights that add up to 1.',
  },
] as const;

interface TableCell {
  readonly text: string;
  readonly masked: boolean;
  readonly label: string;
}

interface HeadView {
  readonly head: number;
  readonly tensor: NamedTensor;
  /** Text about the selected reading position, shown under the grid. */
  readonly summary: string;
}

/** Text and accessible name of one cell. A cell is masked by its position, not by its value. */
function tableCell(stage: TableStage, labels: readonly string[], row: number, col: number, value: number): TableCell {
  const from = `${labels[row]}${row}`;
  const to = `${labels[col]}${col}`;
  const masked = col > row;
  if (masked && stage === 'softmax') {
    return { text: 'masked', masked, label: `Explain why ${from} cannot look at ${to}` };
  }
  if (masked && stage === 'masked') {
    return { text: '−∞', masked, label: `Explain ${from} looking at ${to}: minus infinity, masked` };
  }
  const text = value.toFixed(3);
  const note = masked ? ', removed by the causal mask' : '';
  return { text, masked, label: `Explain ${from} looking at ${to}: ${text}${note}` };
}

/** Section: one heatmap per head, a weights/scores switch, and a table fallback. */
@Component({
  selector: 'app-attention',
  imports: [AttentionExamplePanel, AttentionGrid, ScoreExplanationPanel],
  templateUrl: './attention.html',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class Attention {
  protected readonly store = inject(ModelStore);
  protected readonly mode = signal<AttentionMode>('weights');
  protected readonly helpOpen = signal(false);

  /** The arc diagrams are loaded on demand so they do not grow the initial bundle. */
  private readonly arcsHost = viewChild('arcsHost', { read: ViewContainerRef });

  constructor() {
    effect(() => {
      const host = this.arcsHost();
      if (!host || host.length > 0) return;
      void import('./attention-arcs').then((m) => {
        if (host.length === 0) host.createComponent(m.AttentionArcs);
      });
    });
  }

  protected readonly labels = computed(() =>
    (this.store.forward()?.tokenTexts ?? []).map(tokenLabel),
  );
  protected readonly size = computed(() => this.store.forward()?.tokens.length ?? 0);

  /** One entry per head; the head count comes from /api/model. */
  protected readonly heads = computed<HeadView[]>(() => {
    const count = this.store.model()?.config.heads ?? 0;
    const n = this.size();
    const out: HeadView[] = [];
    for (let head = 0; head < count; head++) {
      const tensor = this.store.attentionTensor(head, this.mode());
      if (!tensor) continue;
      const summary = rowSummary(this.mode(), this.labels(), tensor.values, n, this.store.position());
      out.push({ head, tensor, summary });
    }
    return out;
  });

  protected readonly tableStages = TABLE_STAGES;
  protected readonly tableStage = signal<TableStage>('softmax');
  protected readonly stageInfo = computed(() => TABLE_STAGES.find((s) => s.id === this.tableStage())!);

  /** One table per head, with every cell of the chosen stage's tensor. */
  protected readonly tables = computed(() => {
    const count = this.store.model()?.config.heads ?? 0;
    const n = this.size();
    const labels = this.labels();
    const stage = this.stageInfo();
    return Array.from({ length: count }, (_, head) => head).flatMap((head) => {
      const tensor = this.store.attentionTensor(head, stage.tensor);
      if (!tensor) return [];
      const rows = Array.from({ length: n }, (_, r) => {
        const values = tensor.values.slice(r * n, r * n + n);
        const cells = values.map((v, c) => tableCell(stage.id, labels, r, c, v));
        return { cells };
      });
      return [{ head, rows }];
    });
  });

  protected readonly selectedCell = signal<SelectedCell | null>(null);

  /** The explanation of the selected cell, or null when nothing is selected or the cell no longer exists. */
  protected readonly explanation = computed<ScoreExplanation | null>(() => {
    const sel = this.selectedCell();
    const forward = this.store.forward();
    const headSize = this.store.model()?.config.headSize ?? 0;
    if (!sel || !forward) return null;
    const find = (name: string) => forward.trace.find((t) => t.name === `block0.attn.head${sel.head}.${name}`);
    const q = find('q');
    const k = find('k');
    const scores = find('scores');
    if (!q || !k || !scores) return null;
    return explainScore({
      head: sel.head,
      row: sel.row,
      col: sel.col,
      q: q.values,
      k: k.values,
      headSize,
      size: this.size(),
      scores: scores.values,
      weights: find('weights')?.values ?? null,
    });
  });

  protected selectedIn(head: number): { row: number; col: number } | null {
    const sel = this.selectedCell();
    return sel && sel.head === head ? sel : null;
  }

  protected selectCell(head: number, cell: { row: number; col: number }): void {
    // Clicking the selected cell again closes its calculation.
    this.selectedCell.set(this.isSelected(head, cell.row, cell.col) ? null : { head, row: cell.row, col: cell.col });
  }

  /** Table cells select the cell and the reading position, like a grid click. */
  protected selectTableCell(head: number, row: number, col: number): void {
    this.selectCell(head, { row, col });
    this.store.selectPosition(row);
  }

  protected isSelected(head: number, row: number, col: number): boolean {
    const sel = this.selectedCell();
    return !!sel && sel.head === head && sel.row === row && sel.col === col;
  }

  protected setMode(mode: AttentionMode): void {
    this.mode.set(mode);
  }

  protected selectRow(row: number): void {
    this.store.selectPosition(row);
  }
}
