import { ChangeDetectionStrategy, Component, inject, signal } from '@angular/core';
import { TABLE_PAGE_SIZE, TrainingStore } from './training.store';

/** The numbers behind the charts, paged. A row is selectable and shares the selection with the charts. */
@Component({
  selector: 'app-data-table',
  changeDetection: ChangeDetectionStrategy.OnPush,
  template: `
    <button
      type="button"
      class="btn btn-outline-secondary btn-sm mb-2"
      data-testid="table-toggle"
      [attr.aria-expanded]="open()"
      aria-controls="loss-table"
      (click)="open.set(!open())"
    >
      {{ open() ? 'Hide the table' : 'Show data as a table' }}
    </button>
    @if (open()) {
      <div id="loss-table" data-testid="loss-table">
        <div class="table-responsive">
          <table class="table table-sm">
            <caption class="visually-hidden">
              Training log, page {{ store.tablePage() + 1 }} of {{ store.pageCount() }}
            </caption>
            <thead>
              <tr>
                <th scope="col">Step</th>
                <th scope="col">Learning rate</th>
                <th scope="col">Training loss</th>
                <th scope="col">Validation loss</th>
                <th scope="col">Gradient norm</th>
                <th scope="col">Tokens per second</th>
                <th scope="col">Elapsed (s)</th>
                <th scope="col"><span class="visually-hidden">Select</span></th>
              </tr>
            </thead>
            <tbody>
              @for (row of store.pageRows(); track row.step; let i = $index) {
                <tr [class.table-active]="isSelected(i)">
                  <td>{{ row.step }}</td>
                  <td>{{ row.learningRate.toPrecision(3) }}</td>
                  <td>{{ row.trainLoss.toFixed(4) }}</td>
                  <td>{{ row.validationLoss === null ? 'not measured' : row.validationLoss.toFixed(4) }}</td>
                  <td>{{ row.gradNorm.toFixed(3) }}</td>
                  <td>{{ row.tokensPerSecond.toFixed(0) }}</td>
                  <td>{{ row.elapsedSeconds.toFixed(0) }}</td>
                  <td>
                    <button
                      type="button"
                      class="btn btn-outline-secondary btn-sm"
                      [attr.aria-label]="'Select step ' + row.step"
                      [attr.aria-pressed]="isSelected(i)"
                      (click)="store.select(store.tablePage() * pageSize + i)"
                    >
                      Select
                    </button>
                  </td>
                </tr>
              }
            </tbody>
          </table>
        </div>
        <nav class="d-flex align-items-center gap-2" aria-label="Log pages">
          <button type="button" class="btn btn-outline-secondary btn-sm" [disabled]="store.tablePage() === 0" (click)="store.setPage(store.tablePage() - 1)">Previous</button>
          <span class="small" data-testid="table-page">Page {{ store.tablePage() + 1 }} of {{ store.pageCount() }}</span>
          <button type="button" class="btn btn-outline-secondary btn-sm" [disabled]="store.tablePage() >= store.pageCount() - 1" (click)="store.setPage(store.tablePage() + 1)">Next</button>
        </nav>
      </div>
    }
  `,
})
export class DataTable {
  protected readonly store = inject(TrainingStore);
  protected readonly open = signal(false);
  protected readonly pageSize = TABLE_PAGE_SIZE;

  protected isSelected(indexOnPage: number): boolean {
    return this.store.selected() === this.store.tablePage() * this.pageSize + indexOnPage;
  }
}
