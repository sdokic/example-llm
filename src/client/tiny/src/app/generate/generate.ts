import {
  ChangeDetectionStrategy,
  Component,
  ElementRef,
  Injector,
  OnDestroy,
  afterNextRender,
  computed,
  inject,
  linkedSignal,
  signal,
} from '@angular/core';
import { FormsModule } from '@angular/forms';
import { ApiService, errorMessage, validationErrors } from '../api/api.service';
import { GenerateRequest, GenerateStep } from '../api/models';
import {
  GenerationSettings,
  generationDefaults,
  generationPresets,
  matchingPreset,
} from '../settings/presets';
import { checkNumber, checkSeed, splitServerErrors } from '../settings/validation';
import { ModelStore } from '../state/model.store';
import { InfoTip } from '../info-tip/info-tip';
import { GenerationTimeline } from './generation-timeline';
import { contextSegments, reusePlan } from './generation-view';

export type RunStatus = 'idle' | 'connecting' | 'generating' | 'completed' | 'cancelled' | 'failed';

/** One generation run: the prompt and settings captured at start, and what has arrived since. Never edited by shared input. */
interface Run {
  readonly id: number;
  readonly prompt: string;
  readonly settings: GenerationSettings;
  /** The number of steps requested. */
  readonly total: number;
  readonly status: RunStatus;
  readonly continuation: string;
  readonly received: number;
  /** The server's contextStart for the latest step, or null before the first one. */
  readonly contextStart: number | null;
  readonly failure: string | null;
  /** Every step received, in arrival order (case 018). Never edited after it was added. */
  readonly steps: readonly GenerateStep[];
}

/** Feedback for Copy and Use as prompt, tied to the run it is about. */
interface Feedback {
  readonly runId: number;
  readonly message: string;
  readonly problem: boolean;
}

type Field = 'prompt' | 'temperature' | 'topK' | 'seed' | 'steps';
const FIELDS: readonly Field[] = ['prompt', 'temperature', 'topK', 'seed', 'steps'];

/** What the server rejected, with the values that were sent. A message shows only while its field still has that value. */
interface Rejected {
  readonly sent: Readonly<Record<Field, unknown>>;
  readonly fields: Readonly<Record<string, readonly string[]>>;
  readonly general: readonly string[];
}

/** Generates text after the text in the input box, adding each token as it arrives. */
@Component({
  selector: 'app-generate',
  imports: [FormsModule, GenerationTimeline, InfoTip],
  templateUrl: './generate.html',
  styleUrl: './generate.css',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class Generate implements OnDestroy {
  private readonly api = inject(ApiService);
  private readonly host = inject<ElementRef<HTMLElement>>(ElementRef);
  private readonly injector = inject(Injector);
  protected readonly store = inject(ModelStore);
  private controller: AbortController | null = null;

  protected readonly temperature = signal<number | null>(1);
  protected readonly topK = signal<number | null>(null);
  protected readonly seed = signal<number | null>(1);
  protected readonly steps = signal<number | null>(16);

  private nextRunId = 0;
  protected readonly run = signal<Run | null>(null);
  protected readonly status = computed<RunStatus>(() => this.run()?.status ?? 'idle');
  protected readonly running = computed(() => this.status() === 'connecting' || this.status() === 'generating');
  protected readonly terminal = computed(() => ['completed', 'cancelled', 'failed'].includes(this.status()));
  /** A failure that belongs to no field (service down) and happened before any run started. */
  protected readonly error = signal<string | null>(null);

  protected readonly fullText = computed(() => {
    const r = this.run();
    return r ? r.prompt + r.continuation : '';
  });
  /** Copy and Use as prompt need a finished run with something generated. */
  protected readonly canReuse = computed(() => this.terminal() && (this.run()?.continuation.length ?? 0) > 0);
  protected readonly statusText = computed(() => {
    const r = this.run();
    if (!r) return '';
    switch (r.status) {
      case 'connecting':
        return 'Connecting…';
      case 'generating':
        return `Generating: ${r.received} of ${r.total}`;
      case 'completed':
        return `Completed: ${r.received} of ${r.total}`;
      case 'cancelled':
        return `Cancelled after ${r.received} of ${r.total}`;
      case 'failed':
        return `Failed after ${r.received} of ${r.total}`;
      default:
        return '';
    }
  });
  protected readonly segments = computed(() => {
    const r = this.run();
    return r && r.contextStart !== null ? contextSegments(r.prompt, r.continuation, r.contextStart) : null;
  });
  protected readonly contextLength = computed(() => this.store.model()?.config.contextLength ?? 16);
  protected readonly vocabulary = computed(() => this.store.model()?.vocabulary ?? []);

  /** Show in pipeline: the window one step read becomes the shared prompt. Never starts generation. */
  protected showInPipeline(text: string): void {
    void this.store.setText(text, true);
  }

  /** Set when the result is longer than the input limit and the user asked to reuse it. */
  protected readonly preview = signal<{ readonly runId: number } | null>(null);
  protected readonly previewPlan = computed(() => reusePlan(this.fullText(), this.contextLength()));
  protected readonly feedback = signal<Feedback | null>(null);
  protected readonly runFeedback = computed(() => {
    const f = this.feedback();
    return f && f.runId === this.run()?.id ? f : null;
  });
  /** Shown to assistive technology on a few moments only: start and end of a run, Copy and Apply. */
  protected readonly announcement = signal('');
  /** The full text in a selectable box, after the clipboard refused. */
  protected readonly manualCopy = computed(() => this.runFeedback()?.problem === true);

  private readonly touched = signal<ReadonlySet<Field>>(new Set());
  private readonly submitted = signal(false);
  private readonly rejected = signal<Rejected | null>(null);

  protected readonly limits = computed(() => this.store.model()?.capabilities.generation ?? null);
  protected readonly presets = computed(() => {
    const c = this.store.model()?.capabilities;
    return c ? generationPresets(c) : [];
  });
  protected readonly current = computed<GenerationSettings>(() => ({
    temperature: this.temperature(),
    topK: this.topK(),
    steps: this.steps(),
    seed: this.seed(),
  }));
  /** The name of the preset the settings equal, or Custom after an edit. */
  protected readonly presetName = computed(() => matchingPreset(this.presets(), this.current())?.name ?? 'Custom');

  /** The problem with each field now, judged by the limits the server advertises. */
  private readonly clientErrors = computed<Record<Field, string | null>>(() => {
    const g = this.limits();
    const none: Record<Field, string | null> = { prompt: null, temperature: null, topK: null, seed: null, steps: null };
    if (!g) return none;
    return {
      prompt: this.store.text().length === 0 ? 'Type some text above to continue.' : null,
      temperature: checkNumber(this.temperature(), g.temperature, false),
      topK: checkNumber(this.topK(), g.topK, true),
      seed: checkSeed(this.seed()),
      steps: checkNumber(this.steps(), g.steps, false),
    };
  });

  private value(field: Field): unknown {
    switch (field) {
      case 'prompt':
        return this.store.text();
      case 'temperature':
        return this.temperature();
      case 'topK':
        return this.topK();
      case 'seed':
        return this.seed();
      case 'steps':
        return this.steps();
    }
  }

  /** The message beside a field: its own problem once touched or submitted, else a server message that is still current. */
  protected readonly messages = computed<Record<Field, string | null>>(() => {
    const client = this.clientErrors();
    const touched = this.touched();
    const submitted = this.submitted();
    const rejected = this.rejected();
    const out = {} as Record<Field, string | null>;
    for (const f of FIELDS) {
      const own = touched.has(f) || submitted ? client[f] : null;
      const server = rejected && rejected.sent[f] === this.value(f) ? (rejected.fields[f]?.join(' ') ?? null) : null;
      out[f] = own ?? server;
    }
    return out;
  });

  /** Server messages for fields this form does not know. They stay visible. */
  protected readonly summary = computed<readonly string[]>(() => this.rejected()?.general ?? []);

  protected readonly invalidFields = computed(() => FIELDS.filter((f) => this.messages()[f] !== null));
  /** Reveal advanced field errors while preserving the user's choice when no new error appears. */
  protected readonly advancedOpen = linkedSignal({
    source: () => ({ topK: this.messages().topK, seed: this.messages().seed }),
    computation: (errors, previous): boolean => Boolean(errors.topK || errors.seed) || (previous?.value ?? false),
  });
  protected readonly blocked = computed(
    () => this.limits() === null || FIELDS.some((f) => this.clientErrors()[f] !== null),
  );
  /** Why Generate will not start, in words, so the reason is not only in a tooltip. */
  protected readonly reason = computed<string | null>(() => {
    if (this.limits() === null) return 'The model limits are not loaded. Reload the page.';
    if (this.submitted() && this.blocked()) return 'Generate needs valid settings: fix the marked settings.';
    return null;
  });

  protected touch(field: Field): void {
    this.touched.update((s) => new Set(s).add(field));
  }

  protected applyPreset(id: string): void {
    if (this.running()) return;
    const preset = this.presets().find((p) => p.id === id);
    if (preset) this.set(preset.settings);
  }

  protected restoreDefaults(): void {
    const c = this.store.model()?.capabilities;
    if (!c || this.running()) return;
    this.set(generationDefaults(c));
  }

  private set(s: GenerationSettings): void {
    this.temperature.set(s.temperature);
    this.topK.set(s.topK);
    this.steps.set(s.steps);
    this.seed.set(s.seed);
    this.touched.set(new Set());
    this.submitted.set(false);
    this.rejected.set(null);
    this.error.set(null);
  }

  protected async start(): Promise<void> {
    this.submitted.set(true);
    if (this.blocked()) {
      this.focusFirstInvalid();
      return;
    }
    this.cancel();
    const controller = new AbortController();
    this.controller = controller;
    const prompt = this.store.text();
    const id = ++this.nextRunId;
    const settings = { ...this.current() };
    const sent = Object.fromEntries(FIELDS.map((f) => [f, this.value(f)])) as Record<Field, unknown>;
    const topK = this.topK();
    const request: GenerateRequest = {
      prompt,
      temperature: this.temperature() as number,
      steps: this.steps() as number,
      ...(this.seed() !== null ? { seed: this.seed() as number } : {}),
      ...(topK !== null ? { topK } : {}),
    };
    this.run.set({
      id,
      prompt,
      settings,
      total: request.steps as number,
      status: 'connecting',
      continuation: '',
      received: 0,
      contextStart: null,
      failure: null,
      steps: [],
    });
    this.preview.set(null);
    this.feedback.set(null);
    this.announcement.set('Connecting to the model.');
    this.error.set(null);
    this.rejected.set(null);
    try {
      for await (const event of this.api.generate(request, controller.signal)) {
        if (!this.active(id)) break;
        switch (event.type) {
          case 'started':
            this.patch(id, { status: 'generating' });
            this.announcement.set(`Generating ${event.totalSteps} steps.`);
            break;
          case 'step':
            this.patch(id, (r) => ({
              received: r.received + 1,
              continuation: r.continuation + event.text,
              contextStart: event.contextStart,
              steps: r.steps.length < r.total ? [...r.steps, event] : r.steps,
            }));
            break;
          case 'completed':
            this.finish(id, 'completed', null);
            break;
          case 'error':
            this.finish(id, 'failed', event.message);
            break;
        }
      }
      // The service throws if the stream ends early; this guards any other source that just stops.
      if (this.active(id)) this.finish(id, 'failed', 'The stream ended before the server confirmed completion.');
    } catch (e) {
      // A cancel or a newer run replaced this one: the failure belongs to no current input.
      if (this.active(id) && !controller.signal.aborted) this.fail(id, e, sent);
    } finally {
      if (this.controller === controller) this.controller = null;
    }
  }

  /** True while the run is the current one and has not reached a terminal state. */
  private active(id: number): boolean {
    const r = this.run();
    return r !== null && r.id === id && (r.status === 'connecting' || r.status === 'generating');
  }

  /** Changes the run only if it is still the current, unfinished one. */
  private patch(id: number, change: Partial<Run> | ((r: Run) => Partial<Run>)): void {
    if (!this.active(id)) return;
    this.run.update((r) => (r ? { ...r, ...(typeof change === 'function' ? change(r) : change) } : r));
  }

  /** The one transition to a terminal state. Later calls for the same run do nothing. */
  private finish(id: number, status: 'completed' | 'cancelled' | 'failed', failure: string | null): void {
    if (!this.active(id)) return;
    this.run.update((r) => (r ? { ...r, status, failure } : r));
    this.announcement.set(`${this.statusText()}${failure ? `. ${failure}` : ''}`);
  }

  private fail(id: number, e: unknown, sent: Record<Field, unknown>): void {
    const invalid = validationErrors(e);
    if (invalid) {
      // The server refused the request before streaming: show the messages beside the fields and drop the run.
      this.run.set(null);
      this.announcement.set('');
      const { fields, general } = splitServerErrors(invalid, FIELDS);
      this.rejected.set({ sent, fields, general });
      this.focusFirstInvalid();
      return;
    }
    this.finish(id, 'failed', errorMessage(e));
  }

  /** Copies the captured prompt plus everything received. Reports success only after the clipboard accepted it. */
  protected async copy(): Promise<void> {
    const r = this.run();
    if (!r || !this.canReuse()) return;
    const text = r.prompt + r.continuation;
    try {
      await navigator.clipboard.writeText(text);
      this.report(r.id, `Copied ${text.length} characters.`, false);
    } catch {
      this.report(r.id, 'The browser did not allow copying. Select the text below and copy it yourself.', true);
    }
  }

  /** Use as prompt: apply a result that fits, or open a preview of its last characters. Never starts generation. */
  protected reuse(): void {
    const r = this.run();
    if (!r || !this.canReuse()) return;
    const plan = reusePlan(r.prompt + r.continuation, this.contextLength());
    if (plan.omitted === 0) {
      void this.store.setText(plan.text, true);
      this.report(r.id, 'The text is now the prompt. Nothing was generated.', false);
      return;
    }
    this.preview.set({ runId: r.id });
    afterNextRender(
      () => this.host.nativeElement.querySelector<HTMLElement>('#g-preview-apply')?.focus(),
      { injector: this.injector },
    );
  }

  protected applyPreview(): void {
    const p = this.preview();
    const r = this.run();
    if (!p || !r || p.runId !== r.id || !this.canReuse()) {
      this.preview.set(null);
      return;
    }
    // The limit is read again, so a changed limit cannot let too long a text through.
    const plan = reusePlan(r.prompt + r.continuation, this.contextLength());
    void this.store.setText(plan.text, true);
    this.preview.set(null);
    this.report(r.id, `The last ${plan.text.length} characters are now the prompt. Nothing was generated.`, false);
    document.getElementById('text')?.focus();
  }

  protected cancelPreview(): void {
    this.preview.set(null);
    this.host.nativeElement.querySelector<HTMLElement>('#g-reuse')?.focus();
  }

  private report(runId: number, message: string, problem: boolean): void {
    if (this.run()?.id !== runId) return;
    this.feedback.set({ runId, message, problem });
    this.announcement.set(message);
  }

  /** Moves focus to the first field with a message. Only an explicit submit does this, never typing. */
  private focusFirstInvalid(): void {
    // A repeated submit must reopen the disclosure even if the errors have not changed.
    if (this.messages().topK || this.messages().seed) this.advancedOpen.set(true);
    afterNextRender(
      () => {
        const first = this.invalidFields()[0];
        if (first === 'prompt') document.getElementById('text')?.focus();
        else if (first) this.host.nativeElement.querySelector<HTMLElement>(`#g-${first}`)?.focus();
      },
      { injector: this.injector },
    );
  }

  /** Stops the active run and keeps what arrived. A run that already completed or failed is left as it is. */
  protected cancel(): void {
    const r = this.run();
    if (r && this.active(r.id)) {
      this.finish(r.id, 'cancelled', null);
      this.controller?.abort();
    }
  }

  ngOnDestroy(): void {
    this.cancel();
  }
}
