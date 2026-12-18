import { ChangeDetectionStrategy, Component, computed, inject, signal } from '@angular/core';
import { AttentionStore } from './attention.store';
import { AttentionTable } from './attention-table';
import { HeadCanvas } from './head-canvas';
import { CellRef, cellSentence, cellSizeFor, moveCell } from './heatmap';
import { visibleSpaces } from '../tokens/token-format';

/** One head, large: token labels on both axes, a focusable grid with the weight of the focused cell as text, a table. */
@Component({
  selector: 'app-head-detail',
  changeDetection: ChangeDetectionStrategy.OnPush,
  imports: [HeadCanvas, AttentionTable],
  styleUrl: './head-detail.css',
  template: `
    <section class="card card-body mt-3" aria-labelledby="detail-heading" data-testid="head-detail">
      <h3 id="detail-heading" class="h5">Head in detail</h3>
      @if (head(); as h) {
        <p class="mb-2" data-testid="detail-summary">
          <strong>Head {{ h.head + 1 }} of block {{ store.block() + 1 }}</strong>: {{ h.description }}
          (mean weight on the first token {{ h.meanOnFirstToken.toFixed(2) }}, on the previous token
          {{ h.meanOnPreviousToken.toFixed(2) }}).
        </p>

        @if (store.selectedRow() !== null && store.topAttended().length > 0) {
          <div class="mb-2" data-testid="top-attended">
            <strong>{{ rowName() }}</strong> attends most to:
            <ol class="mb-0 top-list">
              @for (t of store.topAttended(); track t.index) {
                <li>
                  <code>{{ visible(t.display) }}</code> (token {{ t.index + 1 }}), weight {{ t.weight.toFixed(4) }}
                </li>
              }
            </ol>
          </div>
        } @else {
          <p class="small text-body-secondary" data-testid="no-row">Select a word above, or a row in a heatmap, to see what it attends to most.</p>
        }

        <div class="axes-scroll">
          <div
            class="axes"
            tabindex="0"
            role="group"
            aria-label="Large heatmap. Use the arrow keys to move between cells; the weight of the focused cell is read out below."
            aria-describedby="cell-sentence"
            data-testid="detail-grid"
            (keydown)="key($event)"
            (focus)="onFocus()"
          >
            <div class="corner" [style.width.px]="labelWidth"></div>
            <div class="col-labels" [style.margin-left.px]="labelWidth" aria-hidden="true">
              @for (l of labels(); track $index) {
                <span class="col-label" [style.width.px]="cell()" [style.left.px]="$index * cell()">{{ l }}</span>
              }
            </div>
            <div class="body">
              <div class="row-labels" [style.width.px]="labelWidth" aria-hidden="true">
                @for (l of labels(); track $index) {
                  <span class="row-label" [style.height.px]="cell()" [style.line-height.px]="cell()">{{ l }}</span>
                }
              </div>
              <app-head-canvas
                [matrix]="h.weights"
                [cell]="cell()"
                [label]="'Large heatmap of head ' + (h.head + 1)"
                [selectedRow]="store.selectedRow()"
                [focusCell]="focus()"
                (cellHovered)="hover($event)"
                (cellClicked)="clicked($event)"
              />
            </div>
          </div>
        </div>
        <p class="small text-body-secondary mb-1">Rows are the words that look; columns are the words they look at.</p>
        <p id="cell-sentence" class="mb-2" role="status" aria-live="polite" data-testid="cell-sentence">{{ sentence() }}</p>

        <button type="button" class="btn btn-outline-secondary btn-sm mb-2" data-testid="table-toggle" [attr.aria-expanded]="showTable()" aria-controls="attention-table" (click)="showTable.set(!showTable())">
          {{ showTable() ? 'Hide the table' : 'Show as table' }}
        </button>
        @if (showTable()) {
          <app-attention-table id="attention-table" />
        }
      } @else {
        <p class="text-body-secondary mb-0" data-testid="no-head">Select a head to open it large.</p>
      }
    </section>
  `,
})
export class HeadDetail {
  protected readonly store = inject(AttentionStore);
  protected readonly head = this.store.selectedHeadData;
  protected readonly visible = visibleSpaces;
  protected readonly labelWidth = 84;
  protected readonly showTable = signal(false);
  protected readonly focus = signal<CellRef | null>(null);

  protected readonly cell = computed(() => cellSizeFor(this.store.tokens().length, 640, 6, 28));

  private readonly names = computed(() => this.store.tokens().map((t) => t.display));

  /** Axis labels: every token when the cells are tall enough to read them, otherwise every few tokens. */
  protected readonly labels = computed(() => {
    const every = Math.max(1, Math.ceil(11 / this.cell()));
    return this.names().map((d, i) => (i % every === 0 ? visibleSpaces(d.trim() === '' ? d : d.trimStart()).slice(0, 10) : ''));
  });

  protected readonly rowName = computed(() => {
    const row = this.store.selectedRow();
    return row === null ? '' : `Token ${row + 1}, ${this.names()[row]?.trim() || 'space'}`;
  });

  protected readonly sentence = computed(() => {
    const f = this.focus();
    const h = this.head();
    if (!f || !h) return 'Move over the heatmap or focus it and use the arrow keys to read a weight.';
    return cellSentence(this.names(), h.weights, f.row, f.col);
  });

  protected onFocus(): void {
    if (this.focus() === null) {
      const row = this.store.selectedRow() ?? this.store.tokens().length - 1;
      this.focus.set({ row, col: Math.min(row, 0) });
    }
  }

  protected key(event: KeyboardEvent): void {
    const keys = ['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Home', 'End'];
    if (!keys.includes(event.key)) return;
    event.preventDefault();
    const from = this.focus() ?? { row: this.store.selectedRow() ?? 0, col: 0 };
    this.focus.set(moveCell(from, event.key, this.store.tokens().length));
  }

  protected hover(cell: CellRef | null): void {
    if (cell) this.focus.set(cell);
  }

  protected clicked(cell: CellRef | null): void {
    if (!cell) return;
    this.focus.set(cell);
    this.store.selectRow(cell.row);
  }
}
