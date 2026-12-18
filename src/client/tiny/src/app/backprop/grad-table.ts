import { ChangeDetectionStrategy, Component, computed, input } from '@angular/core';
import { NamedTensor } from '../api/models';
import { signWord, signedDecimal, strength } from './format';

/** One gradient tensor as a table. Signed numbers (the sign is in the text) with a blue or orange background. Presentational. */
@Component({
  selector: 'app-grad-table',
  templateUrl: './grad-table.html',
  styleUrl: './grad-table.css',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class GradTable {
  readonly tensor = input.required<NamedTensor>();
  /** One label per row (the input characters). */
  readonly rowLabels = input<readonly string[]>([]);
  readonly columnLabels = input<readonly string[]>([]);
  /** The row to emphasise. */
  readonly highlightRow = input<number | null>(null);

  protected readonly rows = computed(() => (this.tensor().shape.length === 2 ? this.tensor().shape[0] : 1));
  protected readonly cols = computed(() => (this.tensor().shape.length === 2 ? this.tensor().shape[1] : this.tensor().values.length));
  protected readonly max = computed(() => this.tensor().values.reduce((m, v) => Math.max(m, Math.abs(v)), 0));
  protected readonly rowIndexes = computed(() => Array.from({ length: this.rows() }, (_, i) => i));
  protected readonly colIndexes = computed(() => Array.from({ length: this.cols() }, (_, i) => i));

  protected value(row: number, col: number): number {
    return this.tensor().values[row * this.cols() + col];
  }

  protected text(row: number, col: number): string {
    return signedDecimal(this.value(row, col));
  }

  protected label(row: number, col: number): string {
    const v = this.value(row, col);
    return `${signWord(v)}`;
  }

  protected alpha(row: number, col: number): number {
    const v = this.value(row, col);
    return v === 0 ? 0 : 0.12 + 0.48 * strength(v, this.max());
  }

  protected rowName(row: number): string {
    return this.rowLabels()[row] ?? `${row}`;
  }

  protected colName(col: number): string {
    return this.columnLabels()[col] ?? `${col}`;
  }
}
