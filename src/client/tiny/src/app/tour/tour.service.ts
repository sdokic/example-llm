import { DOCUMENT } from '@angular/common';
import { Injectable, InjectionToken, computed, effect, inject, signal, untracked } from '@angular/core';
import { Modification } from '../api/models';
import { ModelStore } from '../state/model.store';
import { STAGES } from '../stages';
import { TOUR_PROMPT, TOUR_STEPS, TourContext, TourStep } from './tour-steps';

export const TOUR_SEEN_KEY = 'tiny-llm-tour-seen';

/** Where the "tour seen" preference lives. Null when storage is unavailable. Tests provide their own. */
export const TOUR_STORAGE = new InjectionToken<Pick<Storage, 'getItem' | 'setItem'> | null>('TOUR_STORAGE', {
  providedIn: 'root',
  factory: () => {
    try {
      return globalThis.localStorage ?? null;
    } catch {
      return null;
    }
  },
});

/** Whether the tour starts by itself on a first visit. Tests of other features switch it off. */
export const TOUR_AUTO_START = new InjectionToken<boolean>('TOUR_AUTO_START', {
  providedIn: 'root',
  factory: () => true,
});

export type TourWorkspace = 'explore' | 'experiments' | 'training' | 'backprop';
export type TourCloseReason = 'finished' | 'skipped' | 'interrupted' | 'failed';

/** What the tour needs from the app shell, which owns the active tab. */
export interface TourHost {
  workspace(): TourWorkspace;
  setWorkspace(workspace: TourWorkspace): void;
}

interface Saved {
  readonly text: string;
  readonly position: number;
  readonly stageIndex: number;
  readonly workspace: TourWorkspace;
  readonly modifications: readonly Modification[];
  readonly openPanels: readonly (readonly [string, boolean])[];
  readonly scrollX: number;
  readonly scrollY: number;
  readonly opener: HTMLElement | null;
}

const PANEL_SELECTOR = '[data-tour-panel]';
const TARGET_CLASS = 'tour-target';

/**
 * State of the guided tour. It borrows the Explore screen: it swaps in a fixed prompt so every step has real values,
 * and puts back what the user had (prompt, position, stage, tab, open panels, scroll) when it ends.
 * It never starts generation, training or an experiment, and it does not touch the saved preference of other features.
 */
@Injectable({ providedIn: 'root' })
export class TourService {
  private readonly store = inject(ModelStore);
  private readonly doc = inject(DOCUMENT);
  private readonly storage = inject(TOUR_STORAGE);
  private readonly autoStart = inject(TOUR_AUTO_START);

  readonly steps = TOUR_STEPS;
  readonly active = signal(false);
  /** True while the tour prompt is being loaded. */
  readonly starting = signal(false);
  readonly stepIndex = signal(0);
  /** Why the tour could not start. Cleared by the next start or by dismiss(). */
  readonly error = signal<string | null>(null);
  /** True when the current step's target is not on the page. The step text is still shown. */
  readonly targetMissing = signal(false);

  readonly step = computed<TourStep>(() => this.steps[this.stepIndex()]);

  /** What step texts read: only while the tour prompt is the loaded trace. */
  readonly context = computed<TourContext | null>(() => {
    const model = this.store.model();
    const forward = this.store.forward();
    if (!this.active() || !model || !forward || this.store.forwardText() !== TOUR_PROMPT) return null;
    return { model, forward, position: forward.tokens.length - 1 };
  });

  readonly stepText = computed(() => {
    const ctx = this.context();
    return ctx ? this.step().text(ctx) : '';
  });

  private host: TourHost | null = null;
  private saved: Saved | null = null;
  private highlighted: Element | null = null;
  private runId = 0;

  constructor() {
    // Typing in the prompt while the tour runs would make the steps disagree with the screen: end the tour.
    effect(() => {
      if (this.active() && !this.starting() && this.store.text() !== TOUR_PROMPT) {
        untracked(() => void this.close('interrupted'));
      }
    });
  }

  attach(host: TourHost): void {
    this.host = host;
  }

  /** Whether storage says the tour was seen. Unavailable storage counts as seen, so it never shows on every load. */
  hasSeen(): boolean {
    if (!this.storage) return true;
    try {
      return this.storage.getItem(TOUR_SEEN_KEY) !== null;
    } catch {
      return true;
    }
  }

  /** Starts the tour on a first visit only. */
  async startIfFirstVisit(): Promise<void> {
    if (!this.autoStart || this.hasSeen()) return;
    await this.start(null);
  }

  async start(opener: HTMLElement | null = this.doc.activeElement as HTMLElement | null): Promise<void> {
    if (this.active() || this.starting()) return;
    this.error.set(null);
    const model = this.store.model();
    if (!model || !this.host) {
      this.error.set('The tour cannot start: the model is not loaded.');
      return;
    }
    const id = ++this.runId;
    this.starting.set(true);
    this.saved = this.capture(opener);
    this.active.set(true);
    this.stepIndex.set(0);
    // The tour never runs an experiment: the user's modifications wait until the tour ends.
    this.store.modifications.set([]);
    this.host.setWorkspace('explore');
    await this.store.setText(TOUR_PROMPT, true);
    if (id !== this.runId) return; // closed or interrupted while loading
    this.starting.set(false);
    if (this.store.forwardText() !== TOUR_PROMPT || !this.store.forward()) {
      const why = this.store.forwardError() ?? 'the server did not answer.';
      await this.close('failed');
      this.error.set(`The tour cannot start: ${why}`);
      return;
    }
    await this.applyStep();
  }

  next(): Promise<void> {
    return this.goTo(this.stepIndex() + 1);
  }

  back(): Promise<void> {
    return this.goTo(this.stepIndex() - 1);
  }

  async goTo(index: number): Promise<void> {
    if (!this.active() || this.starting()) return;
    if (index < 0 || index >= this.steps.length) return;
    this.stepIndex.set(index);
    await this.applyStep();
  }

  dismiss(): void {
    this.error.set(null);
  }

  /** Ends the tour and puts the user's view back. Safe to call when the tour is not active. */
  async close(reason: TourCloseReason): Promise<void> {
    const saved = this.saved;
    if (!this.active() || !saved) return;
    this.runId++;
    this.saved = null;
    this.clearHighlight();
    this.active.set(false);
    this.starting.set(false);
    this.targetMissing.set(false);
    if (reason !== 'failed') this.markSeen();

    this.host?.setWorkspace(saved.workspace);
    for (const [id, open] of saved.openPanels) {
      const panel = this.doc.querySelector<HTMLDetailsElement>(`[data-tour-panel="${id}"]`);
      if (panel) panel.open = open;
    }
    this.store.selectStage(saved.stageIndex);
    this.store.modifications.set(saved.modifications);
    await this.store.setText(saved.text, true);
    this.store.selectPosition(saved.position);
    this.doc.defaultView?.scrollTo(saved.scrollX, saved.scrollY);
    if (saved.opener && saved.opener.isConnected) saved.opener.focus({ preventScroll: true });
  }

  /** Ends the tour at its last step and goes to a place to try next. */
  async finishTo(place: 'experiments' | 'generate' | 'training'): Promise<void> {
    await this.close('finished');
    if (place === 'generate') {
      this.doc.querySelector('[data-tour="generate"]')?.scrollIntoView({ behavior: this.scrollBehavior(), block: 'start' });
    } else {
      this.host?.setWorkspace(place);
    }
  }

  private capture(opener: HTMLElement | null): Saved {
    const view = this.doc.defaultView;
    return {
      text: this.store.text(),
      position: this.store.position(),
      stageIndex: this.store.stageIndex(),
      workspace: this.host!.workspace(),
      modifications: this.store.modifications(),
      openPanels: Array.from(this.doc.querySelectorAll<HTMLDetailsElement>(PANEL_SELECTOR)).map(
        (d) => [d.dataset['tourPanel'] ?? '', d.open] as const,
      ),
      scrollX: view?.scrollX ?? 0,
      scrollY: view?.scrollY ?? 0,
      opener,
    };
  }

  private markSeen(): void {
    try {
      this.storage?.setItem(TOUR_SEEN_KEY, '1');
    } catch {
      // storage unavailable; the tour will not start by itself because hasSeen() treats that as seen
    }
  }

  private scrollBehavior(): ScrollBehavior {
    return this.doc.defaultView?.matchMedia?.('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth';
  }

  private clearHighlight(): void {
    this.highlighted?.classList.remove(TARGET_CLASS);
    this.highlighted = null;
  }

  /** Selects the stage, opens the panel, then outlines the target and scrolls it into view. */
  private async applyStep(): Promise<void> {
    const step = this.step();
    const id = this.runId;
    this.clearHighlight();
    this.targetMissing.set(false);
    if (step.stage) {
      const index = STAGES.findIndex((s) => s.id === step.stage);
      if (index >= 0) this.store.selectStage(index);
    }
    if (step.panel) {
      const panel = this.doc.querySelector<HTMLDetailsElement>(`[data-tour-panel="${step.panel}"]`);
      if (panel) panel.open = true;
    }
    // Let Angular render the stage and the panel before looking for the target.
    await new Promise<void>((resolve) => setTimeout(resolve));
    if (id !== this.runId || !this.active()) return;
    if (!step.anchor) return;
    const target = this.doc.querySelector(`[data-tour="${step.anchor}"]`);
    if (!target || !(target as HTMLElement).getClientRects().length) {
      this.targetMissing.set(true);
      return;
    }
    target.classList.add(TARGET_CLASS);
    this.highlighted = target;
    target.scrollIntoView({ behavior: this.scrollBehavior(), block: 'nearest' });
  }
}
