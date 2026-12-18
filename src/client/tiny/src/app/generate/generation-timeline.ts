import { ChangeDetectionStrategy, Component, computed, input, output, signal } from '@angular/core';
import { GenerateStep } from '../api/models';
import { GenerationSettings } from '../settings/presets';
import {
  candidates,
  charLabel,
  chosenNote,
  isExcluded,
  isForced,
  pageAround,
  percent,
  producedThrough,
  ranked,
  stepWindow,
} from './timeline-view';

/** Entries rendered at once. A run has at most a few hundred steps; this keeps the page light. */
export const TIMELINE_PAGE = 50;

/** One entry per sampled step, and a detail panel for the selected one. Selection is local and never changes a run. */
@Component({
  selector: 'app-generation-timeline',
  templateUrl: './generation-timeline.html',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class GenerationTimeline {
  readonly steps = input.required<readonly GenerateStep[]>();
  readonly settings = input.required<GenerationSettings>();
  readonly prompt = input.required<string>();
  readonly vocabulary = input.required<readonly string[]>();
  /** The longest text Explore accepts. */
  readonly limit = input.required<number>();
  /** Fired by Show in pipeline with the exact window the model saw. */
  readonly showInPipeline = output<string>();

  protected readonly selected = signal<number | null>(null);
  /** The first entry of a page the user moved to, or null to follow the newest entries. */
  private readonly offset = signal<number | null>(null);
  protected readonly notice = signal<string | null>(null);

  protected readonly page = computed(() => {
    const count = this.steps().length;
    return pageAround(count, TIMELINE_PAGE, this.offset() ?? count - TIMELINE_PAGE);
  });
  protected readonly visible = computed(() => {
    const { from, to } = this.page();
    return this.steps().slice(from, to);
  });
  protected readonly hasEarlier = computed(() => this.page().from > 0);
  protected readonly hasLater = computed(() => this.page().to < this.steps().length);

  protected readonly forced = computed(() => isForced(this.settings()));
  protected readonly detail = computed(() => {
    const i = this.selected();
    const step = i === null ? undefined : this.steps()[i];
    if (i === null || !step) return null;
    const size = this.vocabulary().length;
    return {
      index: i,
      step,
      window: stepWindow(this.prompt(), this.steps(), i),
      produced: producedThrough(this.steps(), i),
      rows: ranked(step.probabilities).map((c) => ({
        ...c,
        label: this.label(c.token),
        status:
          c.token === step.token
            ? 'chosen'
            : isExcluded(c.probability, this.settings().topK, size)
              ? 'excluded by top-k'
              : this.forced()
                ? 'not considered'
                : '',
      })),
    };
  });

  protected label(token: number) {
    return charLabel(this.vocabulary()[token] ?? `#${token}`);
  }

  protected summary(step: GenerateStep) {
    const c = candidates(step);
    return {
      ...c,
      top: c.top.map((t) => ({
        ...t,
        label: this.label(t.token),
        excluded: isExcluded(t.probability, this.settings().topK, this.vocabulary().length),
        chosen: t.token === step.token,
      })),
      note: chosenNote(step, this.vocabulary()),
    };
  }

  protected readonly percent = percent;

  protected select(index: number): void {
    this.selected.set(index);
    this.notice.set(null);
  }

  protected earlier(): void {
    this.offset.set(Math.max(0, this.page().from - TIMELINE_PAGE));
  }

  protected later(): void {
    const next = this.page().from + TIMELINE_PAGE;
    this.offset.set(next + TIMELINE_PAGE >= this.steps().length ? null : next);
  }

  protected show(): void {
    const d = this.detail();
    if (!d) return;
    if (d.window.length > this.limit()) {
      this.notice.set(
        `The input for this step has ${d.window.length} characters but the prompt holds ${this.limit()}. Nothing was changed.`,
      );
      return;
    }
    this.notice.set(`The input for step ${d.index} is now the prompt above. Nothing was generated.`);
    this.showInPipeline.emit(d.window);
  }
}
