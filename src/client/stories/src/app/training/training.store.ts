import { Injectable, computed, inject, signal } from '@angular/core';
import { TrainingRun } from '../api/models';
import { ApiUnavailableError, ApiUnreachableError, StoriesApi } from '../api/stories-api.service';

export type TrainingState = 'loading' | 'ready' | 'missing' | 'failed';

/** Rows per page in the data table. */
export const TABLE_PAGE_SIZE = 20;

/** The recorded training run, read-only: loaded from the API when the Training screen opens. */
@Injectable({ providedIn: 'root' })
export class TrainingStore {
  private readonly api = inject(StoriesApi);
  private controller: AbortController | null = null;
  private sequence = 0;

  readonly state = signal<TrainingState>('loading');
  readonly run = signal<TrainingRun | null>(null);
  /** Why there is no run (when `state` is `missing`), and the commands that make the files. */
  readonly reasonCode = signal<string | null>(null);
  readonly reason = signal<string | null>(null);
  readonly howToFix = signal<string[]>([]);
  readonly error = signal<string | null>(null);

  /** Index of the selected row (a point on the charts), or null. */
  readonly selected = signal<number | null>(null);
  readonly tablePage = signal(0);

  readonly rows = computed(() => this.run()?.rows ?? []);
  readonly selectedRow = computed(() => {
    const i = this.selected();
    return i === null ? null : (this.rows()[i] ?? null);
  });
  readonly pageCount = computed(() => Math.max(1, Math.ceil(this.rows().length / TABLE_PAGE_SIZE)));
  readonly pageRows = computed(() => {
    const start = this.tablePage() * TABLE_PAGE_SIZE;
    return this.rows().slice(start, start + TABLE_PAGE_SIZE);
  });

  /** Loads the run. A newer call replaces an older one that is still in flight. */
  async load(): Promise<void> {
    this.controller?.abort();
    const controller = new AbortController();
    this.controller = controller;
    const mine = ++this.sequence;
    this.state.set('loading');
    this.error.set(null);
    try {
      const response = await this.api.trainingRun(controller.signal);
      if (mine !== this.sequence) return;
      if (response.available && response.run) {
        this.run.set(response.run);
        this.selected.set(response.run.rows.length > 0 ? response.run.rows.length - 1 : null);
        this.tablePage.set(0);
        this.state.set('ready');
      } else {
        this.run.set(null);
        this.reasonCode.set(response.reasonCode);
        this.reason.set(response.reason);
        this.howToFix.set(response.howToFix);
        this.state.set('missing');
      }
    } catch (e) {
      if (mine !== this.sequence || controller.signal.aborted) return;
      this.run.set(null);
      this.state.set('failed');
      this.error.set(e instanceof ApiUnreachableError || e instanceof ApiUnavailableError || e instanceof Error ? e.message : 'The run could not be loaded.');
    }
  }

  select(index: number | null): void {
    const max = this.rows().length - 1;
    this.selected.set(index === null || max < 0 ? null : Math.min(Math.max(index, 0), max));
  }

  /** Moves the selection by `delta` rows (arrow keys). Starts from the last row when nothing is selected. */
  move(delta: number): void {
    const current = this.selected() ?? this.rows().length - 1;
    this.select(current + delta);
  }

  setPage(page: number): void {
    this.tablePage.set(Math.min(Math.max(page, 0), this.pageCount() - 1));
  }
}
