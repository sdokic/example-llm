import { ChangeDetectionStrategy, Component, computed, effect, inject, signal, untracked } from '@angular/core';
import { Router } from '@angular/router';
import { StepEvent } from '../api/models';
import { StoriesApi } from '../api/stories-api.service';
import { CandidateBars } from '../bars/candidate-bars';
import { percent } from '../bars/candidate-bars';
import { NextStore } from '../next/next.store';
import { WriteStore } from '../state/write.store';
import { visibleSpaces } from '../tokens/token-format';

/** Candidates shown in each timeline row; the step detail lists all that the run asked for. */
export const TIMELINE_ROW_CANDIDATES = 5;

/**
 * Every step of the last run: the chosen token, its probability and the first candidates. It fills while the story
 * streams and keeps its steps after Stop or an error. Selecting a step opens its full candidate list and the window of
 * text the model saw; Explore this step opens Next token with that text.
 */
@Component({
  selector: 'app-timeline',
  changeDetection: ChangeDetectionStrategy.OnPush,
  templateUrl: './timeline.html',
  styleUrl: './timeline.css',
  imports: [CandidateBars],
})
export class Timeline {
  protected readonly store = inject(WriteStore);
  private readonly api = inject(StoriesApi);
  private readonly next = inject(NextStore);
  private readonly router = inject(Router);

  protected readonly windowText = signal<string | null>(null);
  protected readonly windowPending = signal(0);
  protected readonly windowError = signal<string | null>(null);
  private controller: AbortController | null = null;

  protected readonly rows = computed(() =>
    this.store.steps().map((step) => ({
      step,
      number: step.step + 1,
      text: visibleSpaces(step.display),
      probability: percent(step.probability),
      notFirst: step.candidates.length > 0 && step.candidates[0].tokenId !== step.tokenId,
      top: step.candidates.slice(0, TIMELINE_ROW_CANDIDATES),
    })),
  );

  protected readonly selected = computed(() => {
    const i = this.store.selectedStep();
    const step = i === null ? undefined : this.store.steps()[i];
    return step ? this.detailOf(step) : null;
  });

  constructor() {
    // The text of the window the model saw at the selected step, asked from the server (the client cannot rebuild it
    // from token escapes). A new selection cancels the previous request.
    effect(() => {
      // Only the selection matters: the window of step i never changes while later steps stream in.
      const i = this.store.selectedStep();
      untracked(() => void this.loadWindow(i));
    });
  }

  protected select(step: StepEvent): void {
    this.store.selectStep(this.store.selectedStep() === step.step ? null : step.step);
  }

  protected explore(): void {
    const text = this.windowText();
    if (text === null) return;
    this.next.openWith(text);
    void this.router.navigateByUrl('/next');
  }

  private detailOf(step: StepEvent) {
    const steps = this.store.steps();
    const before = steps.slice(0, step.step).map((s) => s.text).join('');
    return {
      step,
      number: step.step + 1,
      text: visibleSpaces(step.display),
      probability: percent(step.probability),
      sampled: percent(step.sampledProbability),
      cutOff: step.contextStart > 0,
      textSoFar: this.store.runPrompt() + before,
      notFirst: step.candidates.length > 0 && step.candidates[0].tokenId !== step.tokenId,
    };
  }

  private async loadWindow(index: number | null): Promise<void> {
    this.controller?.abort();
    this.controller = null;
    this.windowError.set(null);
    if (index === null || !this.store.steps()[index]) {
      this.windowText.set(null);
      return;
    }
    const ids = this.store.windowIds(index);
    const controller = new AbortController();
    this.controller = controller;
    try {
      const decoded = await this.api.decode(ids, controller.signal);
      if (controller.signal.aborted) return;
      this.windowText.set(decoded.text);
      this.windowPending.set(decoded.pendingBytes);
    } catch (e) {
      if (controller.signal.aborted) return;
      this.windowText.set(null);
      this.windowError.set(e instanceof Error ? e.message : 'The window text could not be loaded.');
    }
  }
}
