import { Injectable, computed, inject, signal } from '@angular/core';
import { ApiUnavailableError, ApiUnreachableError, ApiValidationError, StoriesApi } from '../api/stories-api.service';
import { TokenizeResponse } from '../api/models';
import { ModelStore } from '../state/model.store';
import { TokenDetailStore } from './token-detail.store';

/** Wait after the last keystroke before asking the server (case 028). */
export const TOKENIZE_DEBOUNCE_MS = 250;

export type TokenizeState = 'empty' | 'loading' | 'ready' | 'failed';

export const EXAMPLE_TEXTS: readonly { label: string; text: string }[] = [
  { label: 'A story sentence', text: 'Once upon a time, a little dog named Max.' },
  { label: 'A rare name', text: 'Zorbo and Quixley went to the park.' },
  { label: 'Accents and emoji', text: 'A café with naïve friends 😀' },
  { label: 'The end marker', text: 'The end.<|endoftext|>' },
];

@Injectable({ providedIn: 'root' })
export class TokensStore {
  private readonly api = inject(StoriesApi);
  private readonly models = inject(ModelStore);
  private readonly detail = inject(TokenDetailStore);

  private timer: ReturnType<typeof setTimeout> | null = null;
  private controller: AbortController | null = null;
  private sequence = 0;
  private started = false;

  readonly text = signal('');
  readonly result = signal<TokenizeResponse | null>(null);
  readonly state = signal<TokenizeState>('empty');
  readonly error = signal<string | null>(null);
  /** A message from a server 400 for the text field. */
  readonly fieldError = signal<string | null>(null);

  readonly maxChars = computed(() => this.models.tokenizeLimits()?.maxTextChars ?? null);
  readonly tooLong = computed(() => {
    const max = this.maxChars();
    return max !== null && this.text().length > max;
  });
  /** The text as the server decoded it equals the input. A mismatch is shown as an error (it should never happen). */
  readonly roundTrip = computed(() => {
    const r = this.result();
    return r === null ? null : r.decoded === this.text();
  });

  /** Puts the default text in the box the first time the model is ready. */
  start(initial: string): void {
    if (this.started) return;
    this.started = true;
    this.setText(initial);
  }

  setText(text: string): void {
    this.text.set(text);
    this.fieldError.set(null);
    this.cancelPending();
    if (text === '') {
      this.result.set(null);
      this.error.set(null);
      this.state.set('empty');
      this.detail.clearIfNotIn(null, 'text');
      return;
    }
    if (this.tooLong()) {
      // Nothing is sent; the counter shows the error. The old result stays until the text is valid again.
      this.error.set(null);
      this.state.set(this.result() ? 'ready' : 'empty');
      return;
    }
    this.state.set('loading');
    this.timer = setTimeout(() => void this.run(text), TOKENIZE_DEBOUNCE_MS);
  }

  /** Re-sends the current text (Retry). */
  retry(): void {
    this.setText(this.text());
  }

  private cancelPending(): void {
    if (this.timer !== null) clearTimeout(this.timer);
    this.timer = null;
    this.controller?.abort();
    this.controller = null;
    this.sequence++;
  }

  private async run(text: string): Promise<void> {
    this.timer = null;
    const controller = new AbortController();
    this.controller = controller;
    const mine = ++this.sequence;
    try {
      const response = await this.api.tokenize(text, controller.signal);
      if (mine !== this.sequence) return; // a newer request owns the screen
      this.result.set(response);
      this.error.set(null);
      this.state.set('ready');
      this.detail.clearIfNotIn(response.tokens.map((t) => t.id), 'text');
    } catch (e) {
      if (mine !== this.sequence || controller.signal.aborted) return;
      this.state.set('failed');
      if (e instanceof ApiValidationError) {
        const messages = Object.values(e.fieldErrors).flat();
        this.fieldError.set(messages.join(' ') || e.message);
        this.error.set(null);
      } else if (e instanceof ApiUnreachableError || e instanceof ApiUnavailableError) {
        this.error.set(e.message);
      } else {
        this.error.set(e instanceof Error ? e.message : 'Tokenizing failed.');
      }
    } finally {
      if (this.controller === controller) this.controller = null;
    }
  }
}
