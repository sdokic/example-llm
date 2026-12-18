import { HttpErrorResponse } from '@angular/common/http';
import { Injectable, computed, inject, signal } from '@angular/core';
import { Observable, take } from 'rxjs';
import { ApiService, errorMessage, validationErrors } from '../api/api.service';
import { BackwardLimits, BackwardResponse, NamedTensor, NudgeResult } from '../api/models';
import { flattenWeights } from '../param-map/flatten';
import { DEBOUNCE_MS, ModelStore } from '../state/model.store';
import { backpropStages } from './stages';

export const BACKPROP_INITIAL_TEXT = 'the cat ';

const CANCELLED = Symbol('cancelled');

/** Subscribes to one value. `cancel` unsubscribes (which aborts the HTTP request) and resolves the promise with CANCELLED. */
function callCancellable<T>(source: Observable<T>): { promise: Promise<T | typeof CANCELLED>; cancel: () => void } {
  let cancel = () => {};
  const promise = new Promise<T | typeof CANCELLED>((resolve, reject) => {
    const sub = source.pipe(take(1)).subscribe({ next: resolve, error: reject });
    cancel = () => {
      sub.unsubscribe();
      resolve(CANCELLED);
    };
  });
  return { promise, cancel };
}

export type BackpropStatus = 'empty' | 'too-short' | 'ready';

export interface ParamPick {
  readonly tensor: string;
  readonly index: number;
}

/** Why a step cannot be used, or null when it can. Uses the limits the server published. */
export function stepProblem(step: number | null, limits: BackwardLimits): string | null {
  if (step === null || !Number.isFinite(step)) return 'Enter a number for the step.';
  if (limits.stepNonZero && step === 0) return 'The step cannot be 0.';
  if (step < limits.step.min || step > limits.step.max) {
    return `The step must be between ${limits.step.min} and ${limits.step.max}.`;
  }
  return null;
}

/**
 * State of the Backprop tab. It holds what the server returned (loss, gradients, nudge comparison) and what the user selected.
 * It computes no model values: the loss, every gradient and the nudge comparison come from POST /api/backward.
 */
@Injectable({ providedIn: 'root' })
export class BackpropStore {
  private readonly api = inject(ApiService);
  private readonly model = inject(ModelStore);

  readonly text = signal(BACKPROP_INITIAL_TEXT);
  /** The server's answer, and the text it is for. It is outdated while `updating` is true. */
  readonly result = signal<BackwardResponse | null>(null);
  readonly resultText = signal<string | null>(null);
  readonly updating = signal(false);
  readonly error = signal<string | null>(null);
  readonly retryable = signal(false);
  readonly announcement = signal('');

  readonly position = signal(0);
  readonly stageIndex = signal(0);
  readonly selected = signal<ParamPick | null>(null);
  /** The step as the user set it; null while the field does not hold a number. */
  readonly step = signal<number | null>(null);

  readonly nudge = signal<NudgeResult | null>(null);
  readonly nudging = signal(false);
  readonly nudgeError = signal<string | null>(null);

  private settle: (() => void) | null = null;
  private started = false;
  private version = 0;
  private nudgeVersion = 0;
  private timer: ReturnType<typeof setTimeout> | null = null;
  private cancelRun: (() => void) | null = null;
  private cancelNudge: (() => void) | null = null;

  readonly limits = computed(() => this.model.model()?.capabilities.backward ?? null);
  readonly stages = computed(() => backpropStages(this.model.model()?.config.heads ?? 0));
  readonly stage = computed(() => this.stages()[this.stageIndex()] ?? this.stages()[0]);

  readonly status = computed<BackpropStatus>(() => {
    const length = this.text().length;
    const min = this.limits()?.minTextLength ?? 2;
    return length === 0 ? 'empty' : length < min ? 'too-short' : 'ready';
  });

  /** True when the result on screen is for the text in the box. */
  readonly current = computed(() => this.result() !== null && this.resultText() === this.text() && !this.updating());

  /** Gradients of every parameter in one flat array, the same layout as the parameter map. */
  readonly flatGradients = computed(() => {
    const r = this.result();
    return r ? flattenWeights(r.parameterGradients) : null;
  });

  readonly activationGradients = computed(() => new Map((this.result()?.activationGradients ?? []).map((t) => [t.name, t])));
  readonly forwardTrace = computed(() => new Map((this.result()?.forward.trace ?? []).map((t) => [t.name, t])));

  readonly selectedGradient = computed<number | null>(() => {
    const sel = this.selected();
    const flat = this.flatGradients();
    if (!sel || !flat) return null;
    const t = flat.tensors.find((x) => x.name === sel.tensor);
    if (!t) return null;
    return flat.values[t.offset + sel.index] ?? null;
  });

  readonly selectedWeight = computed<number | null>(() => {
    const sel = this.selected();
    const w = this.model.weights()?.tensors.find((t) => t.name === sel?.tensor);
    return w && sel ? (w.values[sel.index] ?? null) : null;
  });

  readonly stepError = computed(() => {
    const limits = this.limits();
    return limits ? stepProblem(this.step(), limits) : null;
  });

  /** The nudge can run for the current text, selection and step. */
  readonly canNudge = computed(() => this.current() && this.selected() !== null && this.stepError() === null && !this.nudging());

  /** Starts with the default window and step once the model is loaded. Safe to call again. */
  ensureStarted(): void {
    if (this.started || !this.limits()) return;
    this.started = true;
    this.step.set(this.limits()!.step.default);
    void this.setText(this.text(), true);
  }

  /**
   * Sets the training window. The text shows at once; the request waits for a typing pause, or runs now with `immediate`.
   * Resolves when this edit's work is finished or replaced by a newer edit.
   */
  setText(text: string, immediate = false): Promise<void> {
    this.text.set(text);
    this.cancelAll();
    this.clearNudge();
    const version = ++this.version;
    if (this.status() !== 'ready') {
      this.result.set(null);
      this.resultText.set(null);
      this.error.set(null);
      this.retryable.set(false);
      this.updating.set(false);
      this.announcement.set('');
      return Promise.resolve();
    }
    this.updating.set(true);
    this.error.set(null);
    return new Promise<void>((resolve) => {
      const start = () => {
        this.timer = null;
        void this.run(version, text).then(resolve);
      };
      if (immediate) start();
      else {
        this.timer = setTimeout(start, DEBOUNCE_MS);
        this.settle = resolve;
      }
    });
  }

  retry(): Promise<void> {
    return this.setText(this.text(), true);
  }

  selectPosition(position: number): void {
    this.position.set(position);
  }

  selectStage(index: number): void {
    this.stageIndex.set(Math.min(Math.max(0, index), this.stages().length - 1));
  }

  select(pick: ParamPick | null): void {
    this.selected.set(pick);
    this.invalidateNudge();
  }

  setStep(step: number | null): void {
    this.step.set(step);
    this.invalidateNudge();
  }

  /** Runs the nudge check for the selected value on the current window. Only the comparison is kept from the answer. */
  async runNudge(): Promise<void> {
    const sel = this.selected();
    const step = this.step();
    const text = this.text();
    if (!this.canNudge() || !sel || step === null) return;
    this.cancelNudge?.();
    const id = ++this.nudgeVersion;
    this.nudging.set(true);
    this.nudgeError.set(null);
    this.nudge.set(null);
    try {
      const call = callCancellable(this.api.backward({ text, nudge: { tensor: sel.tensor, index: sel.index, step } }));
      this.cancelNudge = call.cancel;
      const response = await call.promise;
      if (response === CANCELLED || id !== this.nudgeVersion) return;
      this.nudge.set(response.nudge);
      this.announcement.set('Nudge check finished.');
    } catch (e) {
      if (id !== this.nudgeVersion) return;
      this.nudgeError.set(this.describe(e));
    } finally {
      if (id === this.nudgeVersion) {
        this.nudging.set(false);
        this.cancelNudge = null;
      }
    }
  }

  private invalidateNudge(): void {
    this.clearNudge();
  }

  private clearNudge(): void {
    this.nudgeVersion++;
    this.cancelNudge?.();
    this.cancelNudge = null;
    this.nudge.set(null);
    this.nudging.set(false);
    this.nudgeError.set(null);
  }

  private cancelAll(): void {
    if (this.timer !== null) {
      clearTimeout(this.timer);
      this.timer = null;
    }
    this.cancelRun?.();
    this.cancelRun = null;
    this.settle?.();
    this.settle = null;
  }

  private async run(version: number, text: string): Promise<void> {
    this.announcement.set('Updating loss and gradients.');
    this.settle = null;
    try {
      const call = callCancellable(this.api.backward({ text }));
      this.cancelRun = call.cancel;
      const response = await call.promise;
      if (response === CANCELLED || version !== this.version) return;
      this.result.set(response);
      this.resultText.set(text);
      this.error.set(null);
      this.retryable.set(false);
      this.position.set(Math.min(this.position(), response.positions.length - 1));
      this.announcement.set(`Loss updated. Mean loss ${response.meanLoss.toFixed(3)}.`);
    } catch (e) {
      if (version !== this.version) return;
      this.result.set(null);
      this.resultText.set(null);
      this.error.set(this.describe(e));
      this.retryable.set(!(e instanceof HttpErrorResponse && e.status === 400));
      this.announcement.set('');
    } finally {
      if (version === this.version) {
        this.updating.set(false);
        this.cancelRun = null;
      }
    }
  }

  private describe(e: unknown): string {
    const invalid = validationErrors(e);
    if (invalid) {
      return Object.entries(invalid.errors)
        .map(([field, messages]) => (field === 'text' ? messages.join(' ') : `${field}: ${messages.join(' ')}`))
        .join(' ');
    }
    return errorMessage(e);
  }
}

export type { NamedTensor };
