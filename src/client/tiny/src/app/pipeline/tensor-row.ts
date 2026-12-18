import { ChangeDetectionStrategy, Component, computed, input, output, signal } from '@angular/core';
import { formatValue, intensity, maxAbs } from '../color';

/** One row of values as colored cells. Strength is relative to the largest value in the row. */
@Component({
  selector: 'app-tensor-row',
  templateUrl: './tensor-row.html',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class TensorRow {
  readonly name = input.required<string>();
  readonly values = input.required<readonly number[]>();
  readonly isOutput = input(false);
  readonly labels = input<readonly string[]>([]);
  /** Optional explanation; when set, an info button next to the name toggles it. */
  readonly info = input<string>('');
  /** When true each value is a button; choosing one emits its index. */
  readonly selectable = input(false);
  readonly jump = input(false);
  readonly selected = input<number | null>(null);
  readonly picked = output<number>();
  protected readonly infoOpen = signal(false);

  protected readonly cells = computed(() => {
    const values = this.values();
    const max = maxAbs(values);
    const labels = this.labels();
    return values.map((v, i) => ({
      label: labels[i] ?? String(i),
      text: formatValue(v),
      exact: String(v),
      alpha: 0.12 + 0.7 * intensity(v, max),
      negative: v < 0,
    }));
  });
}
