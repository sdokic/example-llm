import { ChangeDetectionStrategy, Component, computed, inject } from '@angular/core';
import { ModelStore } from '../state/model.store';
import { tokenLabel } from '../tensor-view';
import { arcLayout } from './arc-layout';
import { rowSummary } from './grid-math';

/** One arc diagram per head: lines from the selected reading position to the positions it looks at. */
@Component({
  selector: 'app-attention-arcs',
  templateUrl: './attention-arcs.html',
  changeDetection: ChangeDetectionStrategy.OnPush,
  styles: `
    .scroll { overflow-x: auto; }
    svg { display: block; width: 100%; height: auto; }
    text { fill: var(--bs-body-color); font-size: 11px; }
    /* A halo keeps printed weights readable where an arc passes behind them. */
    .weight { paint-order: stroke; stroke: var(--bs-body-bg); stroke-width: 4px; }
    .arc { fill: none; stroke: var(--bs-primary); stroke-opacity: 0.65; }
    .node { cursor: pointer; outline: none; }
    .node circle { fill: var(--bs-body-bg); stroke: var(--bs-body-color); stroke-width: 1.5; }
    .node.later circle { stroke-dasharray: 3 2; stroke: var(--bs-secondary-color); }
    .node.later text { fill: var(--bs-secondary-color); }
    .node.selected circle { fill: var(--bs-body-color); stroke-width: 4; }
    .node.selected text { font-weight: 700; text-decoration: underline; }
    .node .focus-ring { fill: none; stroke: none; }
    .node:focus-visible .focus-ring { stroke: var(--bs-primary); stroke-width: 2; }
    @media (forced-colors: active) {
      .arc { stroke: CanvasText; }
      .node:focus-visible .focus-ring { stroke: Highlight; }
    }
  `,
})
export class AttentionArcs {
  protected readonly store = inject(ModelStore);

  protected readonly labels = computed(() =>
    (this.store.forward()?.tokenTexts ?? []).map(tokenLabel),
  );
  /** The selected position, limited to the positions of the current result. */
  protected readonly row = computed(() => Math.min(this.store.position(), this.labels().length - 1));

  protected readonly heads = computed(() => {
    const count = this.store.model()?.config.heads ?? 0;
    const labels = this.labels();
    const size = labels.length;
    const row = this.row();
    if (row < 0) return [];
    return Array.from({ length: count }, (_, head) => head).flatMap((head) => {
      const values = this.store.attentionTensor(head, 'weights')?.values;
      if (!values || values.length < size * size) return [];
      return [
        {
          head,
          ablated: this.store.ablatedHeads().has(head),
          layout: arcLayout(values, size, row),
          summary: rowSummary('weights', labels, values, size, row),
        },
      ];
    });
  });

  protected nodeName(head: number, position: number, weight: number | null | undefined): string {
    const labels = this.labels();
    const name = `${labels[position]}${position}`;
    const reading = `${labels[this.row()]}${this.row()}`;
    const what =
      weight == null
        ? `after ${reading}, so it cannot be looked at`
        : `weight ${weight.toFixed(3)} from ${reading}`;
    return `Head ${head}, ${name}: ${what}. Select as reading position`;
  }

  protected select(event: Event, position: number): void {
    event.preventDefault();
    this.store.selectPosition(position);
  }
}
