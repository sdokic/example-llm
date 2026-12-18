import { ChangeDetectionStrategy, Component, computed, effect, input, signal, untracked } from '@angular/core';
import { FlatState, TensorChange, differenceOf, tensorSummary } from '../param-map/diff';
import { exactValue } from '../param-map/lookup';
import { ParamCanvas } from '../param-map/param-canvas';
import { TrainingStatus } from './training.store';

export type ComparePair = 'start' | 'loaded';
export type CompareScale = 'overall' | 'tensor';
type SortKey = 'size' | 'order';

interface PairOption {
  readonly id: ComparePair;
  readonly label: string;
  readonly note: string;
}

const OPTIONS: Record<ComparePair, PairOption> = {
  start: {
    id: 'start',
    label: 'Start of this run to latest snapshot',
    note: 'What training changed: the latest snapshot minus the random starting weights (step 0).',
  },
  loaded: {
    id: 'loaded',
    label: 'Loaded model to latest snapshot',
    note: 'The distance between two trained states: the model the other sections use and this run. It is not what training changed.',
  },
};

/** A changed parameter, for the table of the largest individual changes. */
export interface ParameterChange {
  readonly tensor: string;
  readonly index: number;
  readonly earlier: string;
  readonly later: string;
  readonly change: string;
}

/** Compares two weight states of the training section with signed per-parameter differences. Presentational: data comes from inputs. */
@Component({
  selector: 'app-training-compare',
  imports: [ParamCanvas],
  templateUrl: './compare.html',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class TrainingCompare {
  readonly baseline = input<FlatState | null>(null);
  readonly latest = input<FlatState | null>(null);
  readonly loaded = input<FlatState | null>(null);
  readonly snapshotStep = input<number | null>(null);
  readonly status = input<TrainingStatus>('idle');
  readonly failed = input(false);

  protected readonly requested = signal<ComparePair>('start');
  protected readonly scaleRule = signal<CompareScale>('overall');
  protected readonly sort = signal<SortKey>('size');
  protected readonly announcement = signal('');

  /** Only pairs that can be computed now. */
  protected readonly available = computed<PairOption[]>(() => {
    if (!this.latest()) return [];
    const out: PairOption[] = [];
    if (this.baseline() && (this.snapshotStep() ?? 0) > 0) out.push(OPTIONS.start);
    if (this.loaded()) out.push(OPTIONS.loaded);
    return out;
  });

  /** Why a pair is not offered, in words. */
  protected readonly unavailable = computed<string[]>(() => {
    if (!this.latest()) return ['Start a run to compare: there is no snapshot of a training copy yet.'];
    const out: string[] = [];
    if (!this.baseline()) out.push('No step 0 snapshot arrived, so the start of the run cannot be compared.');
    else if ((this.snapshotStep() ?? 0) === 0) {
      out.push('Start of run: only the step 0 snapshot exists so far. A later snapshot is needed.');
    }
    if (!this.loaded()) out.push('The loaded model is not available.');
    return out;
  });

  protected readonly pair = computed<ComparePair | null>(() => {
    const list = this.available();
    return list.find((o) => o.id === this.requested())?.id ?? list[0]?.id ?? null;
  });
  protected readonly option = computed(() => {
    const id = this.pair();
    return id ? OPTIONS[id] : null;
  });

  protected readonly earlier = computed(() => (this.pair() === 'loaded' ? this.loaded() : this.baseline()));

  private readonly result = computed(() => {
    const earlier = this.earlier();
    const later = this.latest();
    if (!earlier || !later || !this.pair()) return null;
    return differenceOf(earlier, later);
  });
  protected readonly error = computed(() => {
    const r = this.result();
    return r && 'error' in r ? r.error : null;
  });
  protected readonly diff = computed(() => {
    const r = this.result();
    return r && !('error' in r) ? r : null;
  });

  protected readonly summary = computed<TensorChange[]>(() => {
    const d = this.diff();
    const later = this.latest();
    if (!d || !later) return [];
    const rows = tensorSummary(later.tensors, d.values);
    return this.sort() === 'size' ? rows : [...rows].sort((a, b) => a.offset - b.offset);
  });

  /** One number for the whole map, or the largest change of each tensor by name. */
  protected readonly canvasScale = computed<number | ReadonlyMap<string, number> | null>(() => {
    const d = this.diff();
    if (!d) return null;
    if (this.scaleRule() === 'overall') return d.max;
    return new Map(tensorSummary(this.latest()?.tensors ?? [], d.values).map((r) => [r.name, r.largest]));
  });

  protected readonly scaleText = computed(() => {
    const d = this.diff();
    if (!d) return '';
    return this.scaleRule() === 'overall'
      ? `Full color means a change of ${exactValue(d.max)} or more, the largest absolute change over all parameters.`
      : 'Full color means the largest change of that tensor (see the table). Colors in different tensors are not comparable.';
  });

  /** The ten largest single changes with full precision values. */
  protected readonly top = computed<ParameterChange[]>(() => {
    const d = this.diff();
    const later = this.latest();
    const earlier = this.earlier();
    if (!d || !later || !earlier) return [];
    const order = Array.from(d.values.keys())
      .filter((i) => d.values[i] !== 0)
      .sort((a, b) => Math.abs(d.values[b]) - Math.abs(d.values[a]) || a - b)
      .slice(0, 10);
    return order.map((i) => {
      const t = later.tensors.filter((x) => x.offset <= i).at(-1);
      const v = d.values[i];
      return {
        tensor: t?.name ?? '',
        index: i - (t?.offset ?? 0),
        earlier: exactValue(earlier.values[i]),
        later: exactValue(later.values[i]),
        change: `${v > 0 ? '+' : ''}${exactValue(v)}`,
      };
    });
  });

  protected readonly incomplete = computed(() => this.failed() || this.status() === 'failed');
  protected readonly live = computed(() => ['connecting', 'waiting', 'training'].includes(this.status()));

  constructor() {
    // One polite note when the first comparison appears; refreshes never announce.
    let announced = false;
    effect(() => {
      const has = this.diff() !== null;
      untracked(() => {
        if (has && !announced) this.announcement.set('A weight comparison is available.');
        if (!has) this.announcement.set('');
        announced = has;
      });
    });
  }

  protected where(row: TensorChange): string {
    if (row.largest === 0) return 'no change';
    if (row.shape.length < 2) return `index ${row.largestIndex}`;
    const cols = row.shape[row.shape.length - 1];
    return `index ${row.largestIndex} (row ${Math.floor(row.largestIndex / cols)}, column ${row.largestIndex % cols})`;
  }

  protected exact(v: number): string {
    return exactValue(v);
  }

  protected setPair(value: string): void {
    this.requested.set(value as ComparePair);
  }

  protected setScale(value: string): void {
    this.scaleRule.set(value as CompareScale);
  }

  protected toggleSort(): void {
    this.sort.update((s) => (s === 'size' ? 'order' : 'size'));
  }
}
