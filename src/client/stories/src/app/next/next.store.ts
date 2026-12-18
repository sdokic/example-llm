import { Injectable, computed, inject, signal } from '@angular/core';
import { NextCandidate, NextResponse } from '../api/models';
import { ApiUnavailableError, ApiUnreachableError, ApiValidationError, StoriesApi } from '../api/stories-api.service';
import { ModelStore } from '../state/model.store';
import { checkNumber } from '../state/write-form';
import { TOKENIZE_DEBOUNCE_MS } from '../tokens/tokens.store';

export const EXAMPLE_START = 'Once upon a time, a little';

/** The numbers of candidates offered in the list (each within the API's limit). */
export const CANDIDATE_CHOICES: readonly number[] = [5, 10, 20, 30];

export type NextState = 'idle' | 'loading' | 'ready' | 'failed';
type SettingName = 'temperature' | 'topK' | 'candidates' | 'seed';

/**
 * The Next token screen. The text the user typed (`baseText`) and the tokens they picked (`picked`, by id) are kept
 * apart: a picked token can be half of a character, so the server joins them and sends back `textSoFar`, which is what
 * the box shows. Typing in the box folds the picks into the typed text.
 */
@Injectable({ providedIn: 'root' })
export class NextStore {
  private readonly api = inject(StoriesApi);
  private readonly models = inject(ModelStore);

  private timer: ReturnType<typeof setTimeout> | null = null;
  private controller: AbortController | null = null;
  private sequence = 0;
  private started = false;

  /** What the box shows. */
  readonly text = signal('');
  private baseText = '';
  readonly picked = signal<number[]>([]);

  readonly temperature = signal('');
  readonly topK = signal('');
  readonly candidates = signal('10');
  readonly seed = signal('');

  readonly response = signal<NextResponse | null>(null);
  readonly state = signal<NextState>('idle');
  readonly error = signal<string | null>(null);
  readonly serverErrors = signal<Partial<Record<string, string>>>({});
  readonly announcement = signal('');
  /** The last draw. The bars then still show the distribution it was drawn from, until the options are refreshed. */
  readonly drawn = signal<NextResponse['drawn']>(null);
  readonly stale = signal(false);

  readonly limits = computed(() => this.models.model()?.capabilities.next ?? null);
  readonly maxChars = computed(() => this.limits()?.maxTextChars ?? null);
  readonly tooLong = computed(() => {
    const max = this.maxChars();
    return max !== null && this.text().length > max;
  });

  readonly settingErrors = computed(() => {
    const l = this.limits();
    const errors: Partial<Record<SettingName, string>> = {};
    if (!l) return errors;
    const checks: [SettingName, string, string, (typeof l)['temperature']][] = [
      ['temperature', 'Temperature', this.temperature(), l.temperature],
      ['topK', 'Top-k', this.topK(), l.topK],
      ['candidates', 'Candidates', this.candidates(), l.candidates],
      ['seed', 'Seed', this.seed(), l.seed],
    ];
    for (const [name, label, value, limit] of checks) {
      const message = checkNumber(label, value, limit);
      if (message) errors[name] = message;
    }
    return { ...errors, ...this.serverErrors() };
  });

  /** The text and the three settings the request needs are valid (the seed only matters for a draw). */
  readonly valid = computed(() => {
    const e = this.settingErrors();
    return !this.tooLong() && !e.temperature && !e.topK && !e.candidates;
  });
  readonly canDraw = computed(() => this.valid() && !this.settingErrors().seed && this.models.ready() && this.state() !== 'loading');

  readonly canUndo = computed(() => this.picked().length > 0);
  readonly pendingBytes = computed(() => this.response()?.pendingBytes ?? 0);

  /** Puts the starting text in the box and the defaults in the settings, the first time the API is ready. */
  start(): void {
    if (!this.applyDefaults()) return;
    this.setText(EXAMPLE_START, true);
  }

  /** Fills the settings from the API defaults once. Returns false when it was already done or the limits are unknown. */
  private applyDefaults(): boolean {
    const l = this.limits();
    if (this.started || !l) return false;
    this.started = true;
    this.temperature.set(String(l.temperature.default ?? l.temperature.min));
    this.topK.set(String(l.topK.default ?? 0));
    this.seed.set(String(l.seed.default ?? 0));
    this.candidates.set(String(l.candidates.default ?? 10));
    return true;
  }

  /** The user typed in the box (or an example filled it). Picks are folded into the text. */
  setText(text: string, immediate = false): void {
    this.text.set(text);
    this.baseText = text;
    this.picked.set([]);
    this.resetDraw();
    this.schedule(immediate);
  }

  setSetting(name: SettingName, value: string): void {
    this[name].set(value);
    this.serverErrors.update(({ [name]: _removed, ...rest }) => rest);
    // The seed only matters for a draw; it does not change the distribution.
    if (name === 'seed') return;
    this.resetDraw();
    this.schedule(false);
  }

  /** Appends one candidate by id and shows the distribution after it. */
  pick(candidate: Pick<NextCandidate, 'tokenId' | 'display'>): void {
    this.picked.update((p) => [...p, candidate.tokenId]);
    this.resetDraw();
    this.announce(`Picked token ${candidate.display.trim() === '' ? 'space' : "'" + candidate.display + "'"}, id ${candidate.tokenId}.`);
    this.schedule(true);
  }

  undo(): void {
    if (!this.canUndo()) return;
    this.picked.update((p) => p.slice(0, -1));
    this.resetDraw();
    this.announce('Removed the last picked token.');
    this.schedule(true);
  }

  clear(): void {
    this.setText('', true);
    this.announce('Cleared the text.');
  }

  /** Draws one token with the seed and appends it. The bars keep showing what it was drawn from. */
  draw(): void {
    if (!this.canDraw()) return;
    this.run({ draw: true });
  }

  /** After a draw: show the options for the text that now ends with the drawn token. */
  refresh(): void {
    this.resetDraw();
    this.schedule(true);
  }

  /** Opens the screen with a text, for example the window of a step. Does not start anything else. */
  openWith(text: string): void {
    this.applyDefaults();
    this.setText(text, true);
    this.announce('Opened the text of the selected step.');
  }

  retry(): void {
    this.schedule(true);
  }

  private resetDraw(): void {
    this.drawn.set(null);
    this.stale.set(false);
  }

  private announce(message: string): void {
    this.announcement.set(message);
  }

  private cancelPending(): void {
    if (this.timer !== null) clearTimeout(this.timer);
    this.timer = null;
    this.controller?.abort();
    this.controller = null;
    this.sequence++;
  }

  private schedule(immediate: boolean): void {
    this.cancelPending();
    if (!this.valid() || !this.models.ready()) {
      this.state.set(this.response() ? 'ready' : 'idle');
      return;
    }
    this.state.set('loading');
    if (immediate) this.run({ draw: false });
    else this.timer = setTimeout(() => this.run({ draw: false }), TOKENIZE_DEBOUNCE_MS);
  }

  private run(opts: { draw: boolean }): void {
    this.cancelPending();
    const controller = new AbortController();
    this.controller = controller;
    const mine = ++this.sequence;
    this.state.set('loading');
    this.error.set(null);
    this.api
      .next(
        {
          text: this.baseText,
          temperature: Number(this.temperature()),
          topK: Number(this.topK()),
          candidates: Number(this.candidates()),
          pickedTokenIds: this.picked(),
          ...(opts.draw ? { draw: { seed: Number(this.seed()) } } : {}),
        },
        controller.signal,
      )
      .then((response) => {
        if (mine !== this.sequence) return; // a newer request owns the screen
        this.response.set(response);
        this.text.set(response.textSoFar);
        this.state.set('ready');
        if (opts.draw && response.drawn) {
          this.picked.update((p) => [...p, response.drawn!.tokenId]);
          this.drawn.set(response.drawn);
          this.stale.set(true);
          const shown = response.drawn.display.trim() === '' ? 'space' : `'${response.drawn.display}'`;
          this.announce(`Drew token ${shown}, id ${response.drawn.tokenId}, with probability ${(response.drawn.probability * 100).toFixed(2)} percent.`);
        }
      })
      .catch((e: unknown) => {
        if (mine !== this.sequence || controller.signal.aborted) return;
        this.state.set('failed');
        if (e instanceof ApiValidationError) {
          const mapped: Partial<Record<string, string>> = {};
          for (const [key, messages] of Object.entries(e.fieldErrors)) mapped[key === 'topK' || key === 'candidates' || key === 'temperature' || key === 'seed' ? key : 'text'] = messages.join(' ');
          this.serverErrors.set(mapped);
          this.error.set(mapped['text'] ?? null);
        } else if (e instanceof ApiUnreachableError || e instanceof ApiUnavailableError) {
          this.error.set(e.message);
        } else {
          this.error.set(e instanceof Error ? e.message : 'The request failed.');
        }
      })
      .finally(() => {
        if (this.controller === controller) this.controller = null;
      });
  }
}
