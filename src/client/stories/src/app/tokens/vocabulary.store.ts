import { Injectable, computed, inject, signal } from '@angular/core';
import { VocabularyResponse } from '../api/models';
import { StoriesApi } from '../api/stories-api.service';
import { ModelStore } from '../state/model.store';
import { TOKENIZE_DEBOUNCE_MS } from './tokens.store';

@Injectable({ providedIn: 'root' })
export class VocabularyStore {
  private readonly api = inject(StoriesApi);
  private readonly models = inject(ModelStore);

  private timer: ReturnType<typeof setTimeout> | null = null;
  private controller: AbortController | null = null;
  private sequence = 0;
  private started = false;

  readonly query = signal('');
  readonly offset = signal(0);
  readonly page = signal<VocabularyResponse | null>(null);
  readonly loading = signal(false);
  readonly error = signal<string | null>(null);
  readonly gotoError = signal<string | null>(null);

  readonly pageSize = computed(() => this.models.vocabularyLimits()?.pageSize.default ?? 50);
  readonly total = computed(() => this.page()?.total ?? 0);
  readonly hasPrevious = computed(() => this.offset() > 0);
  readonly hasNext = computed(() => this.offset() + this.pageSize() < this.total());
  /** 1-based, for "page 3 of 82". */
  readonly pageNumber = computed(() => Math.floor(this.offset() / this.pageSize()) + 1);
  readonly pageCount = computed(() => Math.max(1, Math.ceil(this.total() / this.pageSize())));

  /** Loads the first page the first time the screen opens. */
  start(): void {
    if (this.started) return;
    this.started = true;
    this.load();
  }

  setQuery(query: string): void {
    this.query.set(query);
    this.offset.set(0);
    this.cancel();
    this.loading.set(true);
    this.timer = setTimeout(() => this.load(), TOKENIZE_DEBOUNCE_MS);
  }

  next(): void {
    if (this.hasNext()) this.goTo(this.offset() + this.pageSize());
  }

  previous(): void {
    if (this.hasPrevious()) this.goTo(Math.max(0, this.offset() - this.pageSize()));
  }

  /** Shows the page that holds `id` in the full list. Returns false (and says why) when the id does not exist. */
  gotoId(text: string): boolean {
    const size = this.models.vocabSize();
    const trimmed = text.trim();
    const id = Number(trimmed);
    if (trimmed === '' || !Number.isInteger(id) || id < 0 || id >= size) {
      this.gotoError.set(`Enter a whole number from 0 to ${(size - 1).toLocaleString('en-US')}.`);
      return false;
    }
    this.gotoError.set(null);
    this.query.set('');
    this.cancel();
    this.offset.set(Math.floor(id / this.pageSize()) * this.pageSize());
    this.load();
    return true;
  }

  retry(): void {
    this.cancel();
    this.load();
  }

  private goTo(offset: number): void {
    this.cancel();
    this.offset.set(offset);
    this.load();
  }

  private cancel(): void {
    if (this.timer !== null) clearTimeout(this.timer);
    this.timer = null;
    this.controller?.abort();
    this.controller = null;
    this.sequence++;
  }

  private load(): void {
    this.timer = null;
    const controller = new AbortController();
    this.controller = controller;
    const mine = ++this.sequence;
    this.loading.set(true);
    this.error.set(null);
    this.api
      .vocabulary({ offset: this.offset(), limit: this.pageSize(), query: this.query() }, controller.signal)
      .then((page) => {
        if (mine !== this.sequence) return;
        this.page.set(page);
      })
      .catch((e: unknown) => {
        if (mine !== this.sequence || controller.signal.aborted) return;
        this.error.set(e instanceof Error ? e.message : 'The vocabulary could not be loaded.');
      })
      .finally(() => {
        if (mine === this.sequence) this.loading.set(false);
        if (this.controller === controller) this.controller = null;
      });
  }
}
