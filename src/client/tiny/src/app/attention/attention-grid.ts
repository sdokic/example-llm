import {
  ChangeDetectionStrategy,
  Component,
  ElementRef,
  computed,
  inject,
  input,
  output,
  signal,
} from '@angular/core';
import { intensity, maxAbs } from '../color';
import {
  AttentionMode,
  CELL,
  MARGIN_LEFT,
  MARGIN_TOP,
  STEP,
  cellText,
  cellX,
  cellY,
  gridHeight,
  gridWidth,
  isMasked,
  moveCell,
} from './grid-math';

interface Cell {
  readonly row: number;
  readonly col: number;
  readonly x: number;
  readonly y: number;
  readonly masked: boolean;
  readonly negative: boolean;
  readonly opacity: number;
  readonly text: string;
}

/** One head's attention matrix as a labelled SVG grid. Presentational: values come from inputs. */
@Component({
  selector: 'app-attention-grid',
  templateUrl: './attention-grid.html',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class AttentionGrid {
  readonly head = input.required<number>();
  /** Row-major size x size values from the API. */
  readonly values = input.required<readonly number[]>();
  readonly size = input.required<number>();
  /** Display label of each position's character. */
  readonly labels = input.required<readonly string[]>();
  readonly mode = input<AttentionMode>('weights');
  readonly selectedRow = input<number | null>(null);
  /** Id of the element that summarizes the selected row; exposed as the grid's description. */
  readonly describedBy = input<string | null>(null);

  /** Column of the cell whose calculation is shown, in the same row as selectedCellRow. */
  readonly selectedCell = input<{ row: number; col: number } | null>(null);

  readonly rowSelect = output<number>();
  readonly cellSelect = output<{ row: number; col: number }>();

  protected readonly cell = CELL;
  protected readonly step = STEP;
  protected readonly marginLeft = MARGIN_LEFT;
  protected readonly marginTop = MARGIN_TOP;
  protected readonly cellX = cellX;
  protected readonly cellY = cellY;
  protected readonly width = computed(() => gridWidth(this.size()));
  protected readonly height = computed(() => gridHeight(this.size()));
  protected readonly positions = computed(() => Array.from({ length: this.size() }, (_, i) => i));

  private readonly host = inject<ElementRef<HTMLElement>>(ElementRef);
  /** The one cell that is in the tab order (roving tabindex). */
  protected readonly focus = signal({ row: 0, col: 0 });

  protected readonly cells = computed<Cell[]>(() => {
    const n = this.size();
    const values = this.values();
    const labels = this.labels();
    const mode = this.mode();
    const head = this.head();
    // Scores are scaled by the largest visible score of this head. Weights are probabilities: no rescale.
    const visible: number[] = [];
    for (let r = 0; r < n; r++) for (let c = 0; c <= r; c++) visible.push(values[r * n + c]);
    const max = mode === 'scores' ? maxAbs(visible) : 1;
    const out: Cell[] = [];
    for (let row = 0; row < n; row++) {
      for (let col = 0; col < n; col++) {
        const value = values[row * n + col];
        const masked = isMasked(row, col);
        out.push({
          row,
          col,
          x: cellX(col),
          y: cellY(row),
          masked,
          negative: mode === 'scores' && value < 0,
          opacity: masked ? 0 : 0.08 + 0.87 * intensity(value, max),
          text: masked
            ? ''
            : cellText(mode, labels[row] ?? '', row, labels[col] ?? '', col, value),
        });
      }
    }
    return out;
  });

  protected select(cell: Cell): void {
    this.focus.set({ row: cell.row, col: cell.col });
    this.rowSelect.emit(cell.row);
    this.cellSelect.emit({ row: cell.row, col: cell.col });
  }

  protected onKey(event: KeyboardEvent, cell: Cell): void {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      this.select(cell);
      return;
    }
    const next = moveCell(cell.row, cell.col, event.key, this.size());
    if (event.key.startsWith('Arrow') || event.key === 'Home' || event.key === 'End') {
      event.preventDefault();
      this.focus.set(next);
      this.host.nativeElement
        .querySelector<SVGElement>(`[data-row="${next.row}"][data-col="${next.col}"]`)
        ?.focus();
    }
  }

  protected tabIndex(cell: Cell): number {
    const f = this.focus();
    return f.row === cell.row && f.col === cell.col ? 0 : -1;
  }
}
