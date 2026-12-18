import { ChangeDetectionStrategy, Component, computed, inject, input } from '@angular/core';
import { CHECK_TOLERANCE, fmt } from '../attention/score-explanation';
import { ModelStore } from '../state/model.store';
import { tokenLabel } from '../tensor-view';
import { explainEmbedding } from './embedding-explanation';

/** Calculation of one embedding_sum value, shown under its row in the pipeline. */
@Component({
   selector: 'app-embedding-panel',
   changeDetection: ChangeDetectionStrategy.OnPush,
   template: `
    <div class="border rounded p-2 mb-3" role="region" [attr.aria-label]="'How embedding_sum ' + dimension() + ' was calculated'">
      <h3 class="h6">How embedding_sum [ <span class="text-accent">{{ dimension() }}</span> ] was calculated</h3>
      @if (explanation(); as e) {
        <p class="small mb-1" data-testid="embedding-token">
          Position {{ position() }} holds the character [ <span class="text-accent">{{ character() }}</span> ], token id
          {{ tokenId() }}.
        </p>
        <div class="table-responsive">
          <table class="table table-sm tabular small w-100 mb-1" data-testid="embedding-terms">
            <thead>
              <tr>
                <th scope="col">Looked up in</th>
                <th scope="col">Value</th>
                <th scope="col" class="text-end">Number</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <th scope="row">Token table</th>
                <td class="font-monospace">tok_emb[{{ tokenId() }}][<span class="text-accent">{{ dimension() }}</span>]</td>
                <td class="text-end">{{ f(e.token) }}</td>
              </tr>
              <tr>
                <th scope="row">Position table</th>
                <td class="font-monospace">pos_emb[{{ position() }}][<span class="text-accent">{{ dimension() }}</span>]</td>
                <td class="text-end">{{ f(e.place) }}</td>
              </tr>
            </tbody>
            <tfoot>
              <tr class="table-active fw-bold">
                <th scope="row" colspan="2" class="text-warning-emphasis">Sum</th>
                <td class="text-end text-warning-emphasis">{{ f(e.result.computed) }}</td>
              </tr>
            </tfoot>
          </table>
        </div>
        @if (!e.result.matches) {
          <p class="small text-danger mb-1" role="alert">Warning: the two differ by more than {{ tolerance }}.</p>
        }
        <p class="small text-body-secondary mb-0 mt-3">
          The only operation is addition.
          <br>Shown values are rounded, so the last digit can differ.
        </p>
      } @else {
        <p class="small mb-0">The calculation is unavailable: the trace or the weights lack a needed value.</p>
      }
    </div>
  `,
})
export class EmbeddingPanel {
   readonly dimension = input.required<number>();
   private readonly store = inject(ModelStore);
   protected readonly tolerance = CHECK_TOLERANCE;
   protected readonly f = fmt;
   protected readonly position = this.store.position;
   protected readonly tokenId = computed(() => this.store.forward()?.tokens[this.store.position()] ?? -1);
   protected readonly character = computed(() =>
      tokenLabel(this.store.forward()?.tokenTexts[this.store.position()] ?? ''));

   protected readonly explanation = computed(() => {
      const config = this.store.model()?.config;
      const forward = this.store.forward();
      if (!config || !forward) return null;
      const weights = this.store.weights()?.tensors ?? [];
      return explainEmbedding(
         forward.trace, weights, config.dModel, this.tokenId(), this.store.position(), this.dimension());
   });
}
