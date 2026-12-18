import { HttpErrorResponse } from '@angular/common/http';
import { Injectable, computed, inject, signal } from '@angular/core';
import { Observable, Subscription, firstValueFrom, take } from 'rxjs';
import { ApiService, errorMessage, validationErrors } from '../api/api.service';
import {
   ExperimentResponse,
   ForwardResponse,
   Modification,
   ModelInfo,
   NamedTensor,
   WeightsResponse,
} from '../api/models';
import { flattenWeights } from '../param-map/flatten';
import { STAGES } from '../stages';

export const INITIAL_TEXT = 'a fox';
/** Wait this long after the last edit before asking the API for predictions. */
export const DEBOUNCE_MS = 200;

const CANCELLED = Symbol('cancelled');

/** A rejected input (400) will not get better by repeating it, so only other failures offer Retry. */
function isRetryable(e: unknown): boolean {
   return !(e instanceof HttpErrorResponse && e.status === 400);
}

/** Identifies what a modification targets. The server allows one modification per target. */
export function modificationKey(m: Modification): string {
   switch (m.kind) {
      case 'ablateHead':
         return `head:${m.head}`;
      case 'editWeight':
         return `weight:${m.tensor}:${m.index}`;
      case 'swapToken':
         return `swap:${m.position}`;
   }
}

/** Shared state. Holds what the API returned and what the user selected; computes no model values. */
@Injectable({ providedIn: 'root' })
export class ModelStore {
   private readonly api = inject(ApiService);

   readonly model = signal<ModelInfo | null>(null);
   readonly weights = signal<WeightsResponse | null>(null);
   readonly loading = signal(false);
   readonly loadError = signal<string | null>(null);

   readonly text = signal('');
   readonly forward = signal<ForwardResponse | null>(null);
   readonly forwardError = signal<string | null>(null);
   /** The text that `forward` was computed for. It differs from `text` while an edit is pending. */
   readonly forwardText = signal<string | null>(null);
   /** True from a text edit until its result (or error) arrives. The retained result is outdated meanwhile. */
   readonly forwardUpdating = signal(false);
   readonly forwardRetryable = signal(false);
   /** Polite screen reader message. It changes when a request starts and when it completes, never per keystroke. */
   readonly announcement = signal('');
   private textVersion = 0;
   private debounceTimer: ReturnType<typeof setTimeout> | null = null;
   private forwardSub: Subscription | null = null;
   private settleForward: (() => void) | null = null;

   readonly position = signal(0);
   readonly stageIndex = signal(0);
   readonly selectedTensor = signal<string | null>(null);

   /** Active experiment modifications. They never change forward, weights or the other views. */
   readonly modifications = signal<readonly Modification[]>([]);
   readonly experiment = signal<ExperimentResponse | null>(null);
   readonly experimentError = signal<string | null>(null);
   readonly experimentUpdating = signal(false);
   readonly experimentRetryable = signal(false);
   /** Server messages for the modifications that were sent, keyed by modificationKey, so removing or reordering cannot misplace them. */
   readonly experimentIssues = signal<Readonly<Record<string, readonly string[]>>>({});
   /** Tensor and flat index picked by clicking the parameter map, for the weight editor. */
   readonly editTarget = signal<{ tensor: string; index: number } | null>(null);
   private experimentId = 0;
   private experimentSub: Subscription | null = null;
   private settleExperiment: (() => void) | null = null;

   /** Heads that an active modification switches off. */
   readonly ablatedHeads = computed<ReadonlySet<number>>(
      () =>
         new Set(
            this.modifications().flatMap((m) => (m.kind === 'ablateHead' ? [m.head] : [])),
         ),
   );

   /** Flat indices (in the parameter map) of weights that an active modification edits. */
   readonly modifiedCells = computed<ReadonlySet<number>>(() => {
      const flat = this.flat();
      const cells = new Set<number>();
      if (!flat) return cells;
      for (const m of this.modifications()) {
         if (m.kind !== 'editWeight') continue;
         const t = flat.tensors.find((x) => x.name === m.tensor);
         if (t) cells.add(t.offset + m.index);
      }
      return cells;
   });

   readonly stage = computed(() => STAGES[this.stageIndex()]);

   /** Tensor names to highlight in the parameter map. */
   readonly highlight = computed<ReadonlySet<string>>(() => {
      const names = new Set(this.stage().params);
      const selected = this.selectedTensor();
      if (selected) names.add(selected);
      return names;
   });

   /** All weights in one flat array, with the offset of each tensor. */
   readonly flat = computed(() => {
      const w = this.weights();
      return w ? flattenWeights(w.tensors) : null;
   });

   async load(): Promise<void> {
      this.loading.set(true);
      this.loadError.set(null);
      try {
         const [model, weights] = await Promise.all([
            firstValueFrom(this.api.getModel()),
            firstValueFrom(this.api.getWeights()),
         ]);
         this.model.set(model);
         this.weights.set(weights);
      } catch (e) {
         this.loadError.set(errorMessage(e));
         return;
      } finally {
         this.loading.set(false);
      }
      await this.setText(INITIAL_TEXT, true);
   }

   /**
    * Sets the text. The text shows at once; the forward request waits for a typing pause, or runs now with
    * `immediate`. The returned promise settles when this edit's work is finished or replaced by a newer edit.
    */
   setText(text: string, immediate = false): Promise<void> {
      this.text.set(text);
      this.cancelForward();
      this.cancelExperiment();
      const version = ++this.textVersion;
      if (text.length === 0) {
         this.forward.set(null);
         this.forwardText.set(null);
         this.forwardError.set(null);
         this.forwardRetryable.set(false);
         this.forwardUpdating.set(false);
         this.clearExperiment();
         this.announcement.set('');
         return Promise.resolve();
      }
      // Everything shown is for older text. Keep it, marked as outdated, until the new result arrives.
      this.forwardUpdating.set(true);
      this.forwardError.set(null);
      this.experimentError.set(null);
      this.experimentUpdating.set(this.modifications().length > 0);
      return new Promise<void>((resolve) => {
         this.settleForward = resolve;
         const start = () => {
            this.debounceTimer = null;
            void this.runForward(version).then(resolve);
         };
         if (immediate) start();
         else this.debounceTimer = setTimeout(start, DEBOUNCE_MS);
      });
   }

   /** Asks for the predictions again, now, for the latest text. */
   retryForward(): Promise<void> {
      return this.setText(this.text(), true);
   }

   /** Asks for the experiment again, now, for the latest text and modifications. */
   retryExperiment(): Promise<void> {
      return this.refreshExperiment();
   }

   /** Adds a modification. One with the same target (same head, same weight, same position) is replaced. */
   async addModification(mod: Modification): Promise<void> {
      const key = modificationKey(mod);
      // Over the limit nothing is added and no request is made. The editor explains why.
      const max = this.model()?.capabilities.experiment.maxModifications;
      const replaces = this.modifications().some((m) => modificationKey(m) === key);
      if (max === undefined || (this.modifications().length >= max && !replaces)) return;
      this.modifications.update((list) => [...list.filter((m) => modificationKey(m) !== key), mod]);
      await this.refreshExperiment();
   }

   async removeModification(index: number): Promise<void> {
      this.modifications.update((list) => list.filter((_, i) => i !== index));
      await this.refreshExperiment();
   }

   async resetModifications(): Promise<void> {
      this.modifications.set([]);
      await this.refreshExperiment();
   }

   private cancelForward(): void {
      if (this.debounceTimer !== null) {
         clearTimeout(this.debounceTimer);
         this.debounceTimer = null;
      }
      this.forwardSub?.unsubscribe();
      this.forwardSub = null;
      this.settleForward?.();
      this.settleForward = null;
   }

   private cancelExperiment(): void {
      this.experimentId++;
      this.experimentSub?.unsubscribe();
      this.experimentSub = null;
      this.settleExperiment?.();
      this.settleExperiment = null;
   }

   private clearExperiment(): void {
      this.cancelExperiment();
      this.experiment.set(null);
      this.experimentError.set(null);
      this.experimentRetryable.set(false);
      this.experimentIssues.set({});
      this.experimentUpdating.set(false);
   }

   /** Subscribes (so that unsubscribing aborts the HTTP request) and resolves with the first value or rejects. */
   private call<T>(
      source: Observable<T>,
      keep: (sub: Subscription, settle: () => void) => void,
   ): Promise<T | typeof CANCELLED> {
      return new Promise((resolve, reject) => {
         const sub = source.pipe(take(1)).subscribe({ next: resolve, error: reject });
         keep(sub, () => resolve(CANCELLED));
      });
   }

   private async runForward(version: number): Promise<void> {
      const text = this.text();
      this.announcement.set('Updating predictions.');
      try {
         const result = await this.call(this.api.forward(text), (sub, settle) => {
            this.forwardSub = sub;
            this.settleForward = settle;
         });
         if (result === CANCELLED || version !== this.textVersion) return;
         this.forward.set(result);
         this.forwardText.set(text);
         this.forwardError.set(null);
         this.forwardRetryable.set(false);
         this.position.set(result.tokens.length - 1);
         this.announcement.set('Predictions updated.');
      } catch (e) {
         if (version !== this.textVersion) return;
         this.forward.set(null);
         this.forwardText.set(null);
         this.forwardError.set(errorMessage(e));
         this.forwardRetryable.set(isRetryable(e));
         this.clearExperiment();
         this.announcement.set('');
         return;
      } finally {
         if (version === this.textVersion) {
            this.forwardUpdating.set(false);
            this.forwardSub = null;
         }
      }
      await this.refreshExperiment();
   }

   /**
    * Runs the experiment for the current text and modifications. A newer call or a text edit cancels this one.
    * While the forward result is for older text it waits: the forward run calls this again when it arrives.
    */
   private async refreshExperiment(): Promise<void> {
      this.cancelExperiment();
      const id = this.experimentId;
      const text = this.text();
      const mods = this.modifications();
      if (mods.length === 0 || text.length === 0) {
         this.clearExperiment();
         return;
      }
      this.experimentError.set(null);
      this.experimentIssues.set({});
      this.experimentUpdating.set(true);
      if (this.forwardText() !== text || !this.forward()) {
         // No forward result for this text yet. If none is on its way (it failed), there is nothing to wait for.
         if (!this.forwardUpdating()) this.experimentUpdating.set(false);
         return;
      }
      try {
         const result = await this.call(this.api.experiment(text, mods), (sub, settle) => {
            this.experimentSub = sub;
            this.settleExperiment = settle;
         });
         if (result === CANCELLED || id !== this.experimentId) return;
         this.experiment.set(result);
         this.experimentError.set(null);
         this.experimentRetryable.set(false);
      } catch (e) {
         if (id !== this.experimentId) return;
         this.experiment.set(null);
         this.experimentRetryable.set(isRetryable(e));
         const invalid = validationErrors(e);
         if (invalid) {
            // modifications[i].field refers to the list that was sent (mods), not to the list as it is now.
            const issues: Record<string, string[]> = {};
            const general: string[] = [];
            for (const [field, messages] of Object.entries(invalid.errors)) {
               const at = /^modifications\[(\d+)\]/.exec(field);
               const sent = at ? mods[Number(at[1])] : undefined;
               if (sent) (issues[modificationKey(sent)] ??= []).push(...messages);
               else if (field === 'modifications' || field === 'text') general.push(...messages);
               else general.push(...messages.map((m) => `${field}: ${m}`));
            }
            this.experimentIssues.set(issues);
            this.experimentError.set(general.length > 0 ? general.join(' ') : null);
         } else {
            this.experimentError.set(errorMessage(e));
         }
      } finally {
         if (id === this.experimentId) {
            this.experimentUpdating.set(false);
            this.experimentSub = null;
         }
      }
   }

   /** The traced attention tensor of one head ([positions x positions]), or null before a forward pass. */
   attentionTensor(head: number, kind: 'weights' | 'scores' | 'masked_scores'): NamedTensor | null {
      const name = `block0.attn.head${head}.${kind}`;
      return this.forward()?.trace.find((t) => t.name === name) ?? null;
   }

   selectStage(index: number): void {
      this.stageIndex.set(Math.max(0, Math.min(STAGES.length - 1, index)));
   }

   stepStage(delta: number): void {
      this.selectStage(this.stageIndex() + delta);
   }

   selectPosition(position: number): void {
      this.position.set(position);
   }
}
