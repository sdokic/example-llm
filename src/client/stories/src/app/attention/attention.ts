import { ChangeDetectionStrategy, Component, computed, effect, inject, untracked } from '@angular/core';
import { ModelStore } from '../state/model.store';
import { AttentionStore, EXAMPLES } from './attention.store';
import { HeadDetail } from './head-detail';
import { HeadGrid } from './head-grid';
import { HeatLegend } from './heat-legend';
import { TokenStrip } from './token-strip';

/** The Attention screen: which earlier words each word looks at, in every head of one block. */
@Component({
  selector: 'app-attention',
  changeDetection: ChangeDetectionStrategy.OnPush,
  imports: [TokenStrip, HeadGrid, HeadDetail, HeatLegend],
  templateUrl: './attention.html',
})
export class Attention {
  protected readonly store = inject(AttentionStore);
  protected readonly models = inject(ModelStore);
  protected readonly examples = EXAMPLES;

  protected readonly locked = computed(() => !this.models.ready());
  protected readonly blockChoices = computed(() => Array.from({ length: this.store.blocks() }, (_, i) => i));
  protected readonly tokenCountText = computed(() => {
    const r = this.store.response();
    const max = this.store.maxTokens();
    if (!r) return null;
    return `${r.tokenCount.toLocaleString('en-US')}${max === null ? '' : ` / ${max.toLocaleString('en-US')}`} tokens`;
  });

  constructor() {
    effect(() => {
      if (this.models.ready()) untracked(() => this.store.start());
    });
  }

  protected setBlock(event: Event): void {
    this.store.setBlock(Number((event.target as HTMLSelectElement).value));
  }
}
