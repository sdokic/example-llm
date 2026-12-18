import { ChangeDetectionStrategy, Component, computed, effect, ElementRef, inject, signal, viewChild } from '@angular/core';
import { Backprop } from './backprop/backprop';
import { Attention } from './attention/attention';
import { QkvHost } from './attention/qkv-host';
import { Context } from './context/context';
import { Experiments } from './experiments/experiments';
import { FfnHost } from './ffn/ffn-host';
import { LogitsHost } from './logits/logits-host';
import { Generate } from './generate/generate';
import { ParamMap } from './param-map/param-map';
import { Pipeline } from './pipeline/pipeline';
import { FlowGraph } from './pipeline/flow-graph';
import { Probabilities } from './probabilities/probabilities';
import { ModelStore } from './state/model.store';
import { ThemeToggle } from './theme/theme-toggle';
import { TourCard } from './tour/tour-card';
import { TourService } from './tour/tour.service';
import { Training } from './training/training';
import { TrainingStore } from './training/training.store';

export type Workspace = 'explore' | 'experiments' | 'training' | 'backprop';

export const WORKSPACES: readonly { readonly id: Workspace; readonly title: string }[] = [
  { id: 'explore', title: 'Explore' },
  { id: 'experiments', title: 'Experiments' },
  { id: 'training', title: 'Training' },
  { id: 'backprop', title: 'Backprop' },
];

@Component({
  selector: 'app-root',
  imports: [ThemeToggle, Context, ParamMap, Pipeline, FlowGraph, Probabilities, Generate, Attention, QkvHost, FfnHost, LogitsHost, Experiments, Training, Backprop, TourCard],
  templateUrl: './app.html',
  styleUrl: './app.css',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class App {
  protected readonly store = inject(ModelStore);
  protected readonly training = inject(TrainingStore);
  protected readonly tour = inject(TourService);
  protected readonly workspaces = WORKSPACES;

  protected readonly infoOpen = signal(false);
  protected readonly workspace = signal<Workspace>('explore');
  /** Workspaces opened at least once. Their components stay mounted (hidden) so state and streams survive. */
  protected readonly visited = signal<ReadonlySet<Workspace>>(new Set<Workspace>(['explore']));
  /**
   * The prompt, token and parameter map belong to the loaded model, not to the training copy, and are used by Explore and Experiments only.
   * Backprop has its own training-window text box (it needs one more character, the last target).
   */
  protected readonly showContext = computed(() => this.workspace() === 'explore' || this.workspace() === 'experiments');

  private readonly attentionDetails = viewChild<ElementRef<HTMLDetailsElement>>('attentionDetails');

  constructor() {
    // The heatmaps belong to the Attention stage: any other stage starts with them closed.
    effect(() => {
      const stage = this.store.stage().id;
      const details = this.attentionDetails()?.nativeElement;
      if (stage !== 'attention' && details && !this.tour.active()) details.open = false;
    });
    this.tour.attach({
      workspace: () => this.workspace(),
      setWorkspace: (id) => this.select(id, false),
    });
    void this.store.load().then(() => this.tour.startIfFirstVisit());
  }

  protected startTour(event: Event): void {
    void this.tour.start(event.currentTarget as HTMLElement);
  }

  protected retry(): void {
    void this.store.load();
  }

  protected select(id: Workspace, interruptsTour = true): void {
    // Changing tabs by hand ends the tour and puts the user's view back first.
    if (interruptsTour && this.tour.active()) void this.tour.close('interrupted');
    this.workspace.set(id);
    if (!this.visited().has(id)) this.visited.update((v) => new Set(v).add(id));
  }

  /** Standard tabs keyboard pattern: arrows wrap, Home/End jump; focus follows the key, the tab activates too. */
  protected onTabKey(event: KeyboardEvent, index: number): void {
    const last = WORKSPACES.length - 1;
    let next: number;
    switch (event.key) {
      case 'ArrowRight':
        next = index === last ? 0 : index + 1;
        break;
      case 'ArrowLeft':
        next = index === 0 ? last : index - 1;
        break;
      case 'Home':
        next = 0;
        break;
      case 'End':
        next = last;
        break;
      default:
        return;
    }
    event.preventDefault();
    this.select(WORKSPACES[next].id);
    (document.getElementById('tab-' + WORKSPACES[next].id) as HTMLElement | null)?.focus();
  }

  /** The user chose "Go to weight editor" in the parameter map: show it and move focus to the tensor field. */
  protected goToWeightEditor(): void {
    this.select('experiments');
    setTimeout(() => document.getElementById('exp-value')?.focus());
  }
}
