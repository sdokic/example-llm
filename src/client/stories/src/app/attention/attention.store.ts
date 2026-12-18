import { Injectable, computed, inject, signal } from '@angular/core';
import { AttentionHead, AttentionResponse } from '../api/models';
import { ApiUnavailableError, ApiUnreachableError, ApiValidationError, StoriesApi } from '../api/stories-api.service';
import { ModelStore } from '../state/model.store';
import { TOKENIZE_DEBOUNCE_MS } from '../tokens/tokens.store';

export type AttentionState = 'empty' | 'loading' | 'ready' | 'failed';

export const EXAMPLES: readonly { label: string; text: string }[] = [
  { label: 'A dog story', text: 'The dog ran to the park. It was happy.' },
  { label: 'A repeated word', text: 'The cat saw the cat and the cat ran.' },
  { label: 'Opening of a story', text: 'Once upon a time, a little dog named Max lived in a small house.' },
];

/** How many requests are remembered, so going back to a block or a text asks nothing. */
const CACHE_SIZE = 8;

/**
 * The attention screen: the text, the block and the answer for that pair. Selecting a word, a head or a cell never
 * asks the server again: a request depends only on the text and the block.
 */
@Injectable({ providedIn: 'root' })
export class AttentionStore {
  private readonly api = inject(StoriesApi);
  private readonly models = inject(ModelStore);

  private timer: ReturnType<typeof setTimeout> | null = null;
  private controller: AbortController | null = null;
  private sequence = 0;
  private started = false;
  private readonly cache = new Map<string, AttentionResponse>();

  readonly text = signal('');
  readonly block = signal(0);
  readonly response = signal<AttentionResponse | null>(null);
  readonly state = signal<AttentionState>('empty');
  readonly error = signal<string | null>(null);
  readonly fieldError = signal<string | null>(null);

  /** The selected word (a row) and head. Neither triggers a request. */
  readonly selectedRow = signal<number | null>(null);
  readonly selectedHead = signal<number | null>(null);
  readonly announcement = signal('');

  readonly blocks = computed(() => this.models.model()?.config.blocks ?? 0);
  readonly headCount = computed(() => this.models.model()?.config.heads ?? 0);
  /** The longest text the model can look at, in tokens (the context length). */
  readonly maxTokens = computed(() => this.models.model()?.config.context ?? null);
  readonly maxChars = computed(() => this.models.model()?.capabilities.tokenize.maxTextChars ?? null);
  readonly tooLong = computed(() => {
    const max = this.maxChars();
    return max !== null && this.text().length > max;
  });

  readonly tokens = computed(() => this.response()?.tokens ?? []);
  readonly heads = computed(() => this.response()?.heads ?? []);
  readonly selectedHeadData = computed<AttentionHead | null>(() => {
    const h = this.selectedHead();
    return h === null ? null : (this.heads().find((x) => x.head === h) ?? null);
  });

  /** The most attended tokens of the selected row in the selected head: the five largest weights, largest first. */
  readonly topAttended = computed(() => {
    const row = this.selectedRow();
    const head = this.selectedHeadData();
    if (row === null || !head) return [];
    return head.weights[row]
      .map((weight, index) => ({ index, weight, display: this.tokens()[index]?.display ?? '' }))
      .filter((x, i) => i <= row)
      .sort((a, b) => b.weight - a.weight || a.index - b.index)
      .slice(0, 5);
  });

  /** Puts the example text in the box the first time the API is ready. */
  start(): void {
    if (this.started) return;
    this.started = true;
    this.setText(EXAMPLES[0].text, true);
  }

  setText(text: string, immediate = false): void {
    this.text.set(text);
    this.fieldError.set(null);
    this.selectedRow.set(null);
    this.schedule(immediate);
  }

  setBlock(block: number): void {
    this.block.set(block);
    this.schedule(true);
  }

  selectRow(row: number | null): void {
    this.selectedRow.set(row);
    if (row !== null && this.tokens()[row]) {
      const shown = this.tokens()[row].display.trim() === '' ? 'space' : `'${this.tokens()[row].display.trim()}'`;
      this.announcement.set(`Selected token ${row + 1}, ${shown}.`);
      if (this.selectedHead() === null && this.heads().length > 0) this.selectedHead.set(this.heads()[0].head);
    }
  }

  selectHead(head: number | null): void {
    this.selectedHead.set(head);
    if (head !== null) this.announcement.set(`Selected head ${head + 1} of block ${this.block() + 1}.`);
  }

  retry(): void {
    this.schedule(true);
  }

  private cancel(): void {
    if (this.timer !== null) clearTimeout(this.timer);
    this.timer = null;
    this.controller?.abort();
    this.controller = null;
    this.sequence++;
  }

  private schedule(immediate: boolean): void {
    this.cancel();
    const text = this.text();
    if (text === '') {
      this.response.set(null);
      this.error.set(null);
      this.state.set('empty');
      return;
    }
    if (this.tooLong() || !this.models.ready()) {
      this.state.set(this.response() ? 'ready' : 'empty');
      return;
    }
    const key = this.key(text, this.block());
    const cached = this.cache.get(key);
    if (cached) {
      this.show(cached);
      return;
    }
    this.state.set('loading');
    if (immediate) void this.run(text, this.block());
    else this.timer = setTimeout(() => void this.run(text, this.block()), TOKENIZE_DEBOUNCE_MS);
  }

  private key(text: string, block: number): string {
    return `${block}\u0000${text}`;
  }

  private show(response: AttentionResponse): void {
    this.response.set(response);
    this.error.set(null);
    this.state.set('ready');
    // Keep the selection while it still exists in this answer.
    const row = this.selectedRow();
    if (row !== null && row >= response.tokenCount) this.selectedRow.set(null);
    const head = this.selectedHead();
    if (head !== null && !response.heads.some((h) => h.head === head)) this.selectedHead.set(null);
  }

  private async run(text: string, block: number): Promise<void> {
    this.timer = null;
    const controller = new AbortController();
    this.controller = controller;
    const mine = ++this.sequence;
    try {
      const response = await this.api.attention(text, block, controller.signal);
      if (mine !== this.sequence) return; // a newer request owns the screen
      this.cache.set(this.key(text, block), response);
      if (this.cache.size > CACHE_SIZE) this.cache.delete(this.cache.keys().next().value as string);
      this.show(response);
    } catch (e) {
      if (mine !== this.sequence || controller.signal.aborted) return;
      this.state.set('failed');
      if (e instanceof ApiValidationError) {
        this.fieldError.set(Object.values(e.fieldErrors).flat().join(' ') || e.message);
        this.error.set(null);
      } else if (e instanceof ApiUnreachableError || e instanceof ApiUnavailableError) {
        this.error.set(e.message);
      } else {
        this.error.set(e instanceof Error ? e.message : 'The attention could not be loaded.');
      }
    } finally {
      if (this.controller === controller) this.controller = null;
    }
  }
}
