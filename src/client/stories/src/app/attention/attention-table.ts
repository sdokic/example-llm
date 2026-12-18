import { ChangeDetectionStrategy, Component, computed, inject, signal } from '@angular/core';
import { visibleSpaces } from '../tokens/token-format';
import { AttentionStore } from './attention.store';

/** Rows of the table per page. */
export const ATTENTION_TABLE_PAGE = 16;

/** The same numbers as the heatmap of the selected head, as a table: one row per word, one column per word it can look at. */
@Component({
  selector: 'app-attention-table',
  changeDetection: ChangeDetectionStrategy.OnPush,
  template: `
    @if (head(); as h) {
      <div data-testid="attention-table">
        <div class="table-responsive">
          <table class="table table-sm">
            <caption class="visually-hidden">
              Attention weights of head {{ h.head + 1 }}, rows {{ first() + 1 }} to {{ last() }} of {{ total() }}
            </caption>
            <thead>
              <tr>
                <th scope="col">Word (looks)</th>
                @for (t of store.tokens(); track $index) {
                  <th scope="col">{{ $index + 1 }} {{ visible(t.display) }}</th>
                }
              </tr>
            </thead>
            <tbody>
              @for (row of pageRows(); track row.index) {
                <tr>
                  <th scope="row">{{ row.index + 1 }} {{ visible(row.display) }}</th>
                  @for (w of row.weights; track $index) {
                    <td [class.text-body-secondary]="$index > row.index">{{ $index > row.index ? '–' : w.toFixed(4) }}</td>
                  }
                </tr>
              }
            </tbody>
          </table>
        </div>
        <nav class="d-flex align-items-center gap-2" aria-label="Table pages">
          <button type="button" class="btn btn-outline-secondary btn-sm" [disabled]="page() === 0" (click)="page.set(page() - 1)">Previous</button>
          <span class="small" data-testid="table-page">Page {{ page() + 1 }} of {{ pageCount() }}</span>
          <button type="button" class="btn btn-outline-secondary btn-sm" [disabled]="page() >= pageCount() - 1" (click)="page.set(page() + 1)">Next</button>
        </nav>
      </div>
    }
  `,
})
export class AttentionTable {
  protected readonly store = inject(AttentionStore);
  protected readonly head = this.store.selectedHeadData;
  protected readonly visible = visibleSpaces;
  protected readonly page = signal(0);

  protected readonly total = computed(() => this.store.tokens().length);
  protected readonly pageCount = computed(() => Math.max(1, Math.ceil(this.total() / ATTENTION_TABLE_PAGE)));
  protected readonly first = computed(() => Math.min(this.page(), this.pageCount() - 1) * ATTENTION_TABLE_PAGE);
  protected readonly last = computed(() => Math.min(this.first() + ATTENTION_TABLE_PAGE, this.total()));

  protected readonly pageRows = computed(() => {
    const h = this.head();
    if (!h) return [];
    const tokens = this.store.tokens();
    const rows: { index: number; display: string; weights: number[] }[] = [];
    for (let i = this.first(); i < this.last(); i++) rows.push({ index: i, display: tokens[i].display, weights: h.weights[i] });
    return rows;
  });
}
