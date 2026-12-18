import { ChangeDetectionStrategy, Component, computed, inject } from '@angular/core';
import { TrainingStore } from './training.store';

/** Compare reported losses for display only; never compute losses from model values. */
export function lossChange(current: number | null, initial: number | null): string {
  if (current === null || initial === null) return 'Unavailable';
  const difference = current - initial;
  if (difference === 0) return '0.0000 (unchanged)';
  const direction = difference < 0 ? 'lower' : 'higher';
  if (Math.abs(difference) < 0.0001) return `<0.0001 ${direction}`;
  return `${difference > 0 ? '+' : ''}${difference.toFixed(4)} (${direction})`;
}

@Component({
  selector: 'app-training-summary',
  templateUrl: './training-summary.html',
  styleUrl: './training-summary.css',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class TrainingSummary {
  protected readonly store = inject(TrainingStore);
  protected readonly change = lossChange;
  protected readonly current = computed(() => {
    const final = this.store.finalLosses();
    return final ? { ...final, step: this.store.step() } : this.store.latest();
  });
}
