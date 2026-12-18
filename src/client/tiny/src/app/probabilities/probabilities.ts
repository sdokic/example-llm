import { ChangeDetectionStrategy, Component, computed, inject, signal } from '@angular/core';
import { maxAbs } from '../color';
import { ModelStore } from '../state/model.store';
import { tokenLabel } from '../tensor-view';

/** How many of the most likely tokens are listed. */
export const TOP_COUNT = 5;

export type ProbabilityScale = 'absolute' | 'relative';

/** Presentation only: the underlying traced probability is never rounded or changed. */
export function formatProbability(probability: number): string {
  return probability > 0 && probability < 0.001 ? '<0.1%' : `${(probability * 100).toFixed(1)}%`;
}

export function probabilityWidth(probability: number, largest: number, scale: ProbabilityScale): number {
  const fraction = scale === 'absolute' ? probability : largest > 0 ? probability / largest : 0;
  return Number.isFinite(fraction) ? Math.max(0, Math.min(100, fraction * 100)) : 0;
}

export interface ProbabilityBar {
  readonly token: number;
  readonly label: string;
  readonly probability: number;
  readonly percent: number;
}

/** Sorts the probabilities of one position, largest first. Sorting only; the values come from the API. */
export function sortedBars(probabilities: readonly number[], vocabulary: readonly string[]): ProbabilityBar[] {
  const max = maxAbs(probabilities);
  return probabilities
    .map((probability, token) => ({
      token,
      label: tokenLabel(vocabulary[token] ?? String(token)),
      probability,
      percent: probabilityWidth(probability, max, 'relative'),
    }))
    .sort((a, b) => b.probability - a.probability || a.token - b.token);
}

@Component({
  selector: 'app-probabilities',
  templateUrl: './probabilities.html',
  styleUrl: './probabilities.css',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class Probabilities {
  protected readonly store = inject(ModelStore);
  protected readonly scale = signal<ProbabilityScale>('absolute');
  protected readonly percentage = formatProbability;

  protected readonly bars = computed(() => {
    const fwd = this.store.forward();
    const model = this.store.model();
    const t = fwd?.trace.find((x) => x.name === 'probabilities');
    if (!fwd || !model || !t) return [];
    const n = model.vocabulary.length;
    const start = this.store.position() * n;
    return sortedBars(t.values.slice(start, start + n), model.vocabulary);
  });

  /** The most likely tokens only. The full distribution stays available in the trace. */
  protected readonly top = computed(() => this.bars().slice(0, TOP_COUNT));
  protected readonly largest = computed(() => this.bars()[0]?.probability ?? 0);
  protected readonly tied = computed(() => this.largest() > 0 &&
    this.bars().filter(b => b.probability === this.largest()).length > 1);

  protected isLeading(bar: ProbabilityBar): boolean {
    return this.largest() > 0 && bar.probability === this.largest();
  }

  protected width(bar: ProbabilityBar): number {
    return probabilityWidth(bar.probability, this.largest(), this.scale());
  }

  protected changeScale(event: Event): void {
    const value = (event.target as HTMLSelectElement).value;
    if (value === 'absolute' || value === 'relative') this.scale.set(value);
  }

  protected readonly position = this.store.position;
}
