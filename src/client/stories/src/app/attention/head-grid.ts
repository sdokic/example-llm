import { ChangeDetectionStrategy, Component, computed, inject } from '@angular/core';
import { CellRef, cellSizeFor } from './heatmap';
import { AttentionStore } from './attention.store';
import { HeadCanvas } from './head-canvas';

/** Eight small heatmaps, one per head of the chosen block. Selecting a head opens it large; a click on a cell selects its row. */
@Component({
  selector: 'app-head-grid',
  changeDetection: ChangeDetectionStrategy.OnPush,
  imports: [HeadCanvas],
  styles: `
    .grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 0.75rem;
    }
    @media (min-width: 992px) {
      .grid {
        grid-template-columns: repeat(4, minmax(0, 1fr));
      }
    }
    .tile {
      border: 1px solid var(--bs-border-color);
      border-radius: 0.3rem;
      padding: 0.4rem;
      min-width: 0;
    }
    .tile.selected {
      border: 3px solid var(--st-story-border);
      padding: calc(0.4rem - 2px);
    }
    .scroll {
      overflow: auto;
    }
    .head-button {
      display: block;
      width: 100%;
      text-align: left;
      font: inherit;
      color: inherit;
      background: transparent;
      border: 0;
      padding: 0 0 0.3rem;
    }
  `,
  template: `
    <div class="grid" data-testid="head-grid">
      @for (head of store.heads(); track head.head) {
        <div class="tile" [class.selected]="store.selectedHead() === head.head" data-testid="head-tile">
          <button
            type="button"
            class="head-button"
            [attr.aria-pressed]="store.selectedHead() === head.head"
            [attr.aria-label]="'Head ' + (head.head + 1) + ', ' + head.description + '. Select to open it large.'"
            (click)="store.selectHead(head.head)"
          >
            <strong>Head {{ head.head + 1 }}</strong>
            <span class="d-block small text-body-secondary" data-testid="head-label">{{ head.description }}</span>
          </button>
          <div class="scroll">
            <app-head-canvas
              [matrix]="head.weights"
              [cell]="cell()"
              [label]="'Heatmap of head ' + (head.head + 1)"
              [selectedRow]="store.selectedRow()"
              (cellClicked)="click(head.head, $event)"
            />
          </div>
        </div>
      }
    </div>
  `,
})
export class HeadGrid {
  protected readonly store = inject(AttentionStore);

  protected readonly cell = computed(() => cellSizeFor(this.store.tokens().length));

  protected click(head: number, cell: CellRef | null): void {
    if (!cell) return;
    this.store.selectHead(head);
    this.store.selectRow(cell.row);
  }
}
