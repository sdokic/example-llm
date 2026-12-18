import { Injectable, computed, inject, signal } from '@angular/core';
import {
  ApiUnavailableError,
  ApiUnreachableError,
  ApiValidationError,
  StoriesApi,
} from '../api/stories-api.service';
import { GenerationStreamError } from '../api/generation-events';
import { StepEvent } from '../api/models';
import { ModelStore } from './model.store';
import {
  FieldErrors,
  WriteFields,
  defaultFields,
  mapServerErrors,
  toRequest,
  validateFields,
} from './write-form';

export type RunState = 'idle' | 'connecting' | 'writing' | 'completed' | 'stopped' | 'failed';
export type FinishReason = 'endOfStory' | 'length';

const EMPTY_FIELDS: WriteFields = { prompt: '', temperature: '', topK: '', seed: '', maxTokens: '' };

@Injectable({ providedIn: 'root' })
export class WriteStore {
  private readonly api = inject(StoriesApi);
  private readonly models = inject(ModelStore);
  private controller: AbortController | null = null;

  // ---- form ----
  readonly fields = signal<WriteFields>(EMPTY_FIELDS);
  private readonly serverErrors = signal<FieldErrors>({});
  readonly formMessage = signal<string | null>(null);
  private initialized = false;

  readonly errors = computed<FieldErrors>(() => {
    const limits = this.models.limits();
    if (!limits) return {};
    return { ...validateFields(this.fields(), limits), ...this.serverErrors() };
  });
  readonly valid = computed(() => this.models.ready() && Object.keys(this.errors()).length === 0);

  // ---- run ----
  readonly state = signal<RunState>('idle');
  /** The prompt that was sent, kept so the story view does not change while the user edits the box. */
  readonly runPrompt = signal('');
  readonly generated = signal('');
  readonly tokens = signal(0);
  readonly totalTokens = signal(0);
  readonly finishReason = signal<FinishReason | null>(null);
  readonly errorMessage = signal<string | null>(null);
  /** Every step of the last run, filled while streaming. Kept after Stop or an error, cleared when a new run starts. */
  readonly steps = signal<StepEvent[]>([]);
  /** Ids of the prompt tokens of the last run (from the `started` record). */
  readonly promptIds = signal<number[]>([]);
  readonly selectedStep = signal<number | null>(null);

  /** Ids the model saw at a step: from that step's `contextStart` up to (not including) the step's own token. */
  windowIds(step: number): number[] {
    const record = this.steps()[step];
    if (!record) return [];
    const all = [...this.promptIds(), ...this.steps().map((s) => s.tokenId)];
    return all.slice(record.contextStart, this.promptIds().length + step);
  }

  selectStep(step: number | null): void {
    this.selectedStep.set(step);
  }

  /** Text for the screen-reader status line: updated when a run ends, never per token. */
  readonly announcement = signal('');

  readonly busy = computed(() => this.state() === 'connecting' || this.state() === 'writing');
  readonly canWrite = computed(() => this.valid() && !this.busy());
  readonly hasResult = computed(() => this.runPrompt() !== '' || this.generated() !== '');
  readonly progress = computed(() => {
    const total = this.totalTokens();
    return total > 0 ? Math.min(1, this.tokens() / total) : 0;
  });

  /** Longer-than-the-limit result waiting for the user to confirm which part becomes the prompt. */
  readonly promptPreview = signal<{ full: number; kept: string } | null>(null);

  /** Fills the form from the API defaults the first time limits are known. Keeps edits afterwards. */
  ensureDefaults(): void {
    const limits = this.models.limits();
    if (this.initialized || !limits) return;
    this.initialized = true;
    this.fields.set(defaultFields(limits));
  }

  setField(name: keyof WriteFields, value: string): void {
    this.fields.update((f) => ({ ...f, [name]: value }));
    this.serverErrors.update(({ [name]: _removed, ...rest }) => rest);
    this.formMessage.set(null);
  }

  resetToDefaults(): void {
    const limits = this.models.limits();
    if (!limits) return;
    this.serverErrors.set({});
    this.formMessage.set(null);
    this.fields.update((f) => defaultFields(limits, f.prompt));
  }

  /** Moves the whole result into the prompt box, or asks first when it exceeds the prompt limit. */
  useResultAsPrompt(): void {
    const limits = this.models.limits();
    const whole = this.runPrompt() + this.generated();
    if (!limits || whole === '') return;
    if (whole.length <= limits.maxPromptChars) {
      this.setField('prompt', whole);
      this.promptPreview.set(null);
      return;
    }
    this.promptPreview.set({ full: whole.length, kept: whole.slice(whole.length - limits.maxPromptChars) });
  }

  confirmPreview(): void {
    const preview = this.promptPreview();
    if (!preview) return;
    this.setField('prompt', preview.kept);
    this.promptPreview.set(null);
  }

  cancelPreview(): void {
    this.promptPreview.set(null);
  }

  stop(): void {
    this.controller?.abort();
  }

  /** Sends the form to the API and consumes the stream. Resolves when the run has ended in some state. */
  async write(): Promise<void> {
    if (!this.canWrite()) return;
    const request = toRequest(this.fields());
    const controller = new AbortController();
    this.controller = controller;

    this.state.set('connecting');
    this.runPrompt.set(request.prompt);
    this.generated.set('');
    this.tokens.set(0);
    this.totalTokens.set(request.maxTokens);
    this.finishReason.set(null);
    this.errorMessage.set(null);
    this.formMessage.set(null);
    this.promptPreview.set(null);
    this.announcement.set('');
    this.steps.set([]);
    this.promptIds.set([]);
    this.selectedStep.set(null);

    let terminal = false;
    try {
      for await (const event of this.api.generate(request, controller.signal)) {
        switch (event.type) {
          case 'started':
            this.totalTokens.set(event.totalSteps);
            this.promptIds.set(event.promptTokens.map((t) => t.id));
            this.state.set('writing');
            break;
          case 'step':
            this.generated.update((t) => t + event.text);
            this.steps.update((all) => [...all, event]);
            this.tokens.set(event.step + 1);
            break;
          case 'completed':
            // The server's text also carries characters that were still incomplete at the last step.
            this.generated.set(event.text);
            this.tokens.set(event.generatedTokens);
            this.finishReason.set(event.finishReason);
            this.state.set('completed');
            terminal = true;
            break;
          case 'error':
            this.fail(event.message);
            terminal = true;
            break;
        }
      }
      if (!terminal) this.fail('The connection closed before the story was finished.');
    } catch (e) {
      if (controller.signal.aborted) {
        this.state.set('stopped');
      } else if (e instanceof ApiValidationError) {
        const mapped = mapServerErrors(e.fieldErrors);
        this.serverErrors.set(mapped.fields);
        this.formMessage.set(mapped.other.length > 0 ? mapped.other.join(' ') : null);
        this.runPrompt.set('');
        this.state.set('idle');
        this.announcement.set('The server rejected some fields. Check the form.');
        return;
      } else if (e instanceof ApiUnreachableError) {
        this.fail(e.message);
      } else if (e instanceof ApiUnavailableError) {
        this.fail(e.code === 'busy' ? 'The server is busy writing other stories. Try again in a moment.' : e.message);
      } else if (e instanceof GenerationStreamError) {
        this.fail(e.message);
      } else {
        this.fail(e instanceof Error ? e.message : 'Writing failed.');
      }
    } finally {
      if (this.controller === controller) this.controller = null;
    }
    this.announce();
  }

  private fail(message: string): void {
    this.errorMessage.set(message);
    this.state.set('failed');
  }

  private announce(): void {
    const n = this.tokens();
    const count = `${n} token${n === 1 ? '' : 's'}`;
    switch (this.state()) {
      case 'completed':
        this.announcement.set(
          this.finishReason() === 'endOfStory'
            ? `Story finished: ${count}, the model ended the story.`
            : `Story finished: ${count}, the token limit was reached.`,
        );
        break;
      case 'stopped':
        this.announcement.set(`Stopped after ${count}. The text written so far is kept.`);
        break;
      case 'failed':
        this.announcement.set(`Writing failed after ${count}: ${this.errorMessage() ?? 'unknown error'}`);
        break;
    }
  }
}
