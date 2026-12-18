import { Injectable, computed, inject, signal } from '@angular/core';
import { CopyCheckResponse } from '../api/models';
import { ApiUnavailableError, ApiValidationError, StoriesApi } from '../api/stories-api.service';
import { ModelStore } from '../state/model.store';
import { WriteStore } from '../state/write.store';

export type CopyCheckState = 'idle' | 'checking' | 'done' | 'failed' | 'unavailable';

/**
 * Checks a finished story against the training slice (server side). The result is tied to the exact text that was
 * checked, so it disappears from the story as soon as a new run changes the text, and checking again gives the same marks.
 */
@Injectable({ providedIn: 'root' })
export class CopyCheckStore {
  private readonly api = inject(StoriesApi);
  private readonly models = inject(ModelStore);
  private readonly write = inject(WriteStore);
  private controller: AbortController | null = null;
  private sequence = 0;

  readonly includePrompt = signal(false);
  readonly state = signal<CopyCheckState>('idle');
  readonly result = signal<CopyCheckResponse | null>(null);
  readonly error = signal<string | null>(null);
  /** Commands that make the slice, when the server says it is missing. */
  readonly howToFix = signal<string[]>([]);
  /** The text the result is about, and how much of it was sent. */
  readonly checkedText = signal('');
  readonly cutAt = signal<number | null>(null);

  readonly maxChars = computed(() => this.models.copyCheckLimits()?.maxTextChars ?? null);

  /** The text a check would send now: the story, with the prompt in front when asked. */
  readonly wholeText = computed(() => (this.includePrompt() ? this.write.runPrompt() : '') + this.write.generated());

  /** Only after a run ended, and only when there is text. */
  readonly canCheck = computed(() => {
    const s = this.write.state();
    return (s === 'completed' || s === 'stopped' || s === 'failed') && this.wholeText().length > 0 && this.state() !== 'checking' && this.models.ready();
  });

  /** The result, while it still describes the text on screen. */
  readonly current = computed(() => {
    const r = this.result();
    if (!r) return null;
    const shown = (this.checkedWithPrompt() ? this.write.runPrompt() : '') + this.write.generated();
    return this.checkedText().length > 0 && this.checkedText() === shown.slice(0, this.checkedText().length) ? r : null;
  });
  private readonly checkedWithPrompt = signal(false);

  /** Where the story starts inside the checked text. */
  readonly storyOffset = computed(() => (this.checkedWithPrompt() ? this.write.runPrompt().length : 0));

  async check(): Promise<void> {
    if (!this.canCheck()) return;
    this.controller?.abort();
    const controller = new AbortController();
    this.controller = controller;
    const mine = ++this.sequence;

    const whole = this.wholeText();
    const max = this.maxChars();
    const text = max !== null && whole.length > max ? whole.slice(0, max) : whole;
    this.checkedWithPrompt.set(this.includePrompt());
    this.checkedText.set(text);
    this.cutAt.set(text.length < whole.length ? text.length : null);
    this.state.set('checking');
    this.error.set(null);
    this.howToFix.set([]);
    this.result.set(null);
    try {
      const response = await this.api.copyCheck(text, null, controller.signal);
      if (mine !== this.sequence) return; // a newer check owns the screen
      this.result.set(response);
      this.state.set('done');
    } catch (e) {
      if (mine !== this.sequence || controller.signal.aborted) return;
      if (e instanceof ApiUnavailableError) {
        this.state.set('unavailable');
        this.error.set(e.message);
        this.howToFix.set(e.code === 'slice-unavailable' ? ['dotnet run -c Release --project src/llm/stories/Llm.Stories.Trainer -- make-slices'] : []);
      } else {
        this.state.set('failed');
        this.error.set(e instanceof ApiValidationError || e instanceof Error ? e.message : 'The check failed.');
      }
    }
  }
}
