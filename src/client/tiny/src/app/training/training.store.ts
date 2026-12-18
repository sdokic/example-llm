import { Injectable, OnDestroy, computed, inject, signal } from '@angular/core';
import { Subscription } from 'rxjs';
import { validationErrors } from '../api/api.service';
import { NamedTensor, TrainRequest, TrainingStreamItem } from '../api/models';
import { TrainingSettings, matchingPreset, trainingDefaults, trainingPresets } from '../settings/presets';
import { checkNumber, checkSeed, splitServerErrors } from '../settings/validation';
import { ModelStore } from '../state/model.store';
import { TrainingService } from '../api/training.service';
import { flattenWeights } from '../param-map/flatten';

/**
 * Where the run is. `connecting` and `waiting` come before training: connecting while the hub opens, waiting after it opened
 * and before the server accepted the run. Only `training` is training time.
 */
export type TrainingStatus = 'idle' | 'connecting' | 'waiting' | 'training' | 'completed' | 'stopped' | 'failed';

export interface LossPoint {
  readonly step: number;
  readonly training: number;
  readonly validation: number;
}

export interface SampleEntry {
  readonly step: number;
  readonly text: string;
}

/** The most samples kept. The oldest are dropped. */
export const MAX_SAMPLES = 200;

/** The most loss points a valid run can report: 20000 steps at a report every 10 steps, plus step 0. */
export const MAX_POINTS = 2001;

/** How often the training time display advances between server reports. */
export const TICK_MS = 250;

export type TrainingField = 'seed' | 'steps' | 'learningRate';
export const TRAINING_FIELDS: readonly TrainingField[] = ['seed', 'steps', 'learningRate'];

/** What the server rejected, with the values that were sent. A message shows only while its field still has that value. */
interface Rejected {
  readonly sent: Readonly<Record<TrainingField, number | null>>;
  readonly fields: Readonly<Record<string, readonly string[]>>;
  readonly general: readonly string[];
}

/** Starting values of the form before the server's defaults are known. */
export const DEFAULTS = { seed: 42, steps: 6000, learningRate: 0.01 } as const;

/**
 * State of the training section. Holds what the server streamed (losses, snapshots) and the form settings. It computes no model
 * values. Events of an older run are ignored. Loss progress and snapshots are separate: the loss step and the snapshot step can
 * differ, and a progress event never touches the weights or the samples.
 */
@Injectable({ providedIn: 'root' })
export class TrainingStore implements OnDestroy {
  private readonly service = inject(TrainingService);
  private readonly model = inject(ModelStore);
  private subscription: Subscription | null = null;
  private runId = 0;
  private timer: ReturnType<typeof setInterval> | null = null;
  private serverElapsed = 0;
  private anchor = 0;

  /** The clock used between server reports. Replaceable in tests. */
  readonly clock = { now: (): number => performance.now() };

  readonly seed = signal<number | null>(DEFAULTS.seed);
  readonly steps = signal<number | null>(DEFAULTS.steps);
  readonly learningRate = signal<number | null>(DEFAULTS.learningRate);

  private readonly touched = signal<ReadonlySet<TrainingField>>(new Set());
  readonly submitted = signal(false);
  private readonly rejected = signal<Rejected | null>(null);

  readonly limits = computed(() => this.model.model()?.capabilities.training ?? null);
  readonly presets = computed(() => {
    const c = this.model.model()?.capabilities;
    return c ? trainingPresets(c) : [];
  });
  readonly current = computed<TrainingSettings>(() => ({
    seed: this.seed(),
    steps: this.steps(),
    learningRate: this.learningRate(),
  }));
  /** The name of the preset the settings equal, or Custom after an edit. */
  readonly presetName = computed(() => matchingPreset(this.presets(), this.current())?.name ?? 'Custom');

  private readonly clientErrors = computed<Record<TrainingField, string | null>>(() => {
    const t = this.limits();
    if (!t) return { seed: null, steps: null, learningRate: null };
    return {
      seed: checkSeed(this.seed()),
      steps: checkNumber(this.steps(), t.steps, true),
      learningRate: checkNumber(this.learningRate(), t.learningRate, true),
    };
  });
  /** The message beside each field: its own problem once touched or submitted, else a server message still current. */
  readonly messages = computed<Record<TrainingField, string | null>>(() => {
    const client = this.clientErrors();
    const rejected = this.rejected();
    const out = {} as Record<TrainingField, string | null>;
    for (const f of TRAINING_FIELDS) {
      const own = this.touched().has(f) || this.submitted() ? client[f] : null;
      const server = rejected && rejected.sent[f] === this[f]() ? (rejected.fields[f]?.join(' ') ?? null) : null;
      out[f] = own ?? server;
    }
    return out;
  });
  readonly invalidFields = computed(() => TRAINING_FIELDS.filter((f) => this.messages()[f] !== null));
  readonly summary = computed<readonly string[]>(() => this.rejected()?.general ?? []);
  readonly blocked = computed(() => this.limits() === null || TRAINING_FIELDS.some((f) => this.clientErrors()[f] !== null));
  /** Why Start will not run, in words. */
  readonly reason = computed<string | null>(() => {
    if (this.limits() === null) return 'The model limits are not loaded. Reload the page.';
    if (this.submitted() && this.blocked()) return 'Start needs valid settings: fix the fields marked below.';
    return null;
  });

  readonly status = signal<TrainingStatus>('idle');
  readonly error = signal<string | null>(null);
  /** Said by a polite live region. Set only on lifecycle changes and errors, never per progress event or clock tick. */
  readonly announcement = signal('');

  /** The step of the latest loss report. */
  readonly step = signal(0);
  readonly totalSteps = signal(0);
  readonly uniformLoss = signal<number | null>(null);
  readonly points = signal<readonly LossPoint[]>([]);
  readonly samples = signal<readonly SampleEntry[]>([]);
  readonly tensors = signal<readonly NamedTensor[] | null>(null);
  /** The step the shown weights and the latest sample were captured at. Null until the first snapshot. */
  readonly snapshotStep = signal<number | null>(null);
  /** Step-0 reported losses, independent of the weight snapshot baseline and chart retention. */
  readonly initialLosses = signal<Pick<LossPoint, 'training' | 'validation'> | null>(null);
  readonly finalLosses = signal<{ training: number; validation: number } | null>(null);
  /** Training time in milliseconds: from the server accepting the run. It does not include connecting or waiting. */
  readonly elapsedMs = signal(0);

  /** True while a run is active, including connecting and waiting. */
  readonly running = computed(() => {
    const s = this.status();
    return s === 'connecting' || s === 'waiting' || s === 'training';
  });
  readonly latest = computed(() => this.points().at(-1) ?? null);
  readonly latestSample = computed(() => this.samples().at(-1) ?? null);
  readonly flat = computed(() => {
    const t = this.tensors();
    return t ? flattenWeights(t) : null;
  });
  /** The untrained starting weights of this run: the step 0 snapshot. Never replaced by a later snapshot; cleared with the run. */
  readonly baseline = signal<readonly NamedTensor[] | null>(null);
  readonly baselineFlat = computed(() => {
    const t = this.baseline();
    return t ? flattenWeights(t) : null;
  });
  readonly hasData = computed(() => this.points().length > 0 || this.tensors() !== null);

  /** True while the training time display is advancing. For tests. */
  get ticking(): boolean {
    return this.timer !== null;
  }

  touch(field: TrainingField): void {
    this.touched.update((s) => new Set(s).add(field));
  }

  /** Fills the form with the settings. It starts nothing and does nothing during a run. */
  applySettings(s: TrainingSettings): void {
    if (this.running()) return;
    this.seed.set(s.seed);
    this.steps.set(s.steps);
    this.learningRate.set(s.learningRate);
    this.touched.set(new Set());
    this.submitted.set(false);
    this.rejected.set(null);
    this.error.set(null);
  }

  applyPreset(id: string): void {
    const preset = this.presets().find((p) => p.id === id);
    if (preset) this.applySettings(preset.settings);
  }

  restoreDefaults(): void {
    const c = this.model.model()?.capabilities;
    if (c) this.applySettings(trainingDefaults(c));
  }

  /** Starts a run. Returns false, without opening a connection, when a run is active or a setting is invalid. */
  start(): boolean {
    if (this.running()) return false;
    this.submitted.set(true);
    if (this.blocked()) return false;
    this.clear();
    this.rejected.set(null);
    const sent = { seed: this.seed(), steps: this.steps(), learningRate: this.learningRate() };
    const run = ++this.runId;
    const request: TrainRequest = {
      ...(this.seed() !== null ? { seed: this.seed() as number } : {}),
      ...(this.steps() !== null ? { steps: this.steps() as number } : {}),
      ...(this.learningRate() !== null ? { learningRate: this.learningRate() as number } : {}),
    };
    this.status.set('connecting');
    this.announcement.set('Connecting to the training service.');
    this.subscription = this.service.run(request).subscribe({
      next: (item) => {
        if (run === this.runId) this.apply(item);
      },
      error: (e: unknown) => {
        if (run !== this.runId) return;
        const invalid = validationErrors(e);
        if (invalid) {
          this.finish('idle');
          const { fields, general } = splitServerErrors(invalid, TRAINING_FIELDS);
          this.rejected.set({ sent, fields, general });
          this.announcement.set('Training did not start. Fix the marked settings.');
          return;
        }
        this.finish('failed');
        const message = e instanceof Error ? e.message : 'Training failed.';
        this.error.set(message);
        this.announcement.set(`Training failed. ${message}`);
      },
      complete: () => {
        if (run !== this.runId || !this.running()) return;
        // The stream ended without a completed event: treat it as a dropped connection.
        this.finish('failed');
        this.error.set('The connection to the training service closed before the run finished.');
        this.announcement.set('Training failed. The connection closed.');
      },
    });
    return true;
  }

  /** Ends the stream and keeps what is shown. Also cancels a run that is still connecting or waiting. */
  stop(): void {
    if (!this.running()) return;
    const wasTraining = this.status() === 'training';
    this.runId++;
    this.finish('stopped');
    this.announcement.set(
      wasTraining ? `Training stopped at step ${this.step()}.` : 'Stopped before training started.',
    );
  }

  /** Clears the chart, the map and the samples. Does nothing while a run is active. */
  reset(): void {
    if (this.running()) return;
    this.runId++;
    this.clear();
    this.status.set('idle');
    this.announcement.set('Training view cleared.');
  }

  /** Advances the displayed training time from the local clock. Called by the timer; public so tests can drive it. */
  tick(): void {
    if (this.status() !== 'training') return;
    this.elapsedMs.update((shown) => Math.max(shown, this.serverElapsed + (this.clock.now() - this.anchor)));
  }

  ngOnDestroy(): void {
    this.runId++;
    this.stopTimer();
    this.subscription?.unsubscribe();
    this.subscription = null;
  }

  private finish(status: TrainingStatus): void {
    this.stopTimer();
    this.subscription?.unsubscribe();
    this.subscription = null;
    this.status.set(status);
  }

  private clear(): void {
    this.stopTimer();
    this.error.set(null);
    this.step.set(0);
    this.totalSteps.set(0);
    this.uniformLoss.set(null);
    this.points.set([]);
    this.samples.set([]);
    this.tensors.set(null);
    this.baseline.set(null);
    this.snapshotStep.set(null);
    this.finalLosses.set(null);
    this.initialLosses.set(null);
    this.elapsedMs.set(0);
    this.serverElapsed = 0;
  }

  private startTimer(): void {
    this.stopTimer();
    this.timer = setInterval(() => this.tick(), TICK_MS);
  }

  private stopTimer(): void {
    if (this.timer !== null) clearInterval(this.timer);
    this.timer = null;
  }

  /** Takes the server's elapsed time as the new base. The display never goes backwards. */
  private reconcile(serverMs: number): void {
    this.serverElapsed = Math.max(this.serverElapsed, serverMs);
    this.anchor = this.clock.now();
    this.elapsedMs.update((shown) => Math.max(shown, this.serverElapsed));
  }

  private apply(item: TrainingStreamItem): void {
    switch (item.type) {
      case 'connecting':
        this.status.set('connecting');
        break;
      case 'connected':
        this.status.set('waiting');
        this.announcement.set('Connected. Waiting for training to start.');
        break;
      case 'started':
        this.totalSteps.set(item.totalSteps);
        this.uniformLoss.set(item.uniformLoss);
        this.status.set('training');
        this.serverElapsed = 0;
        this.anchor = this.clock.now();
        this.startTimer();
        this.announcement.set('Training started.');
        break;
      case 'progress':
        if (item.step === 0 && this.initialLosses() === null) {
          this.initialLosses.set({ training: item.trainingLoss, validation: item.validationLoss });
        }
        this.reconcile(item.elapsedMs);
        this.step.set(item.step);
        this.points.update((p) =>
          [...p, { step: item.step, training: item.trainingLoss, validation: item.validationLoss }].slice(-MAX_POINTS),
        );
        break;
      case 'snapshot':
        this.reconcile(item.elapsedMs);
        this.snapshotStep.set(item.step);
        this.samples.update((s) => [...s, { step: item.step, text: item.sample }].slice(-MAX_SAMPLES));
        this.tensors.set(item.tensors);
        // The server sends a snapshot at step 0 first (case 015). Only that one is the baseline, and only once per run.
        if (item.step === 0 && this.baseline() === null) this.baseline.set(item.tensors);
        break;
      case 'completed':
        this.step.set(item.step);
        this.finalLosses.set({ training: item.trainingLoss, validation: item.validationLoss });
        this.finish('completed');
        this.serverElapsed = Math.max(this.serverElapsed, item.elapsedMs);
        this.elapsedMs.set(item.elapsedMs);
        this.announcement.set(
          `Training completed. Training loss ${item.trainingLoss.toFixed(4)}, validation loss ${item.validationLoss.toFixed(4)}.`,
        );
        break;
    }
  }
}
