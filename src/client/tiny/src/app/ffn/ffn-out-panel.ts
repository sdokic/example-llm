import { ChangeDetectionStrategy, Component, computed, inject, input } from '@angular/core';
import { CHECK_TOLERANCE, fmt } from '../attention/score-explanation';
import { MathComponent } from '../math/math';
import { ModelStore } from '../state/model.store';
import { explainOutput } from './ffn-explanation';

/** Calculation of one block0.ffn.out value, shown under its row in the pipeline. */
@Component({
   selector: 'app-ffn-out-panel',
   imports: [MathComponent],
   changeDetection: ChangeDetectionStrategy.OnPush,
   template: `
    <div class="border rounded p-2 mb-3" role="region" [attr.aria-label]="'How block0.ffn.out ' + dimension() + ' was calculated'">
      <h3 class="h6">How block0.ffn.out [ <span class="text-accent">{{ dimension() }}</span> ] was calculated</h3>
      @if (explanation(); as e) {
        <app-math [formula]="formula()" [display]="true" />
        <div class="d-flex flex-wrap align-items-start column-gap-4">
          <div class="table-responsive scroll-box-20" tabindex="0" role="group" aria-label="All products">
            <table class="table table-sm tabular small table-wider mb-1" data-testid="out-terms">
              <thead>
                <tr>
                  <th scope="col">i</th>
                  <th scope="col" class="text-end">block0.ffn.act[i]</th>
                  <th scope="col" class="text-end">w2[i][{{ dimension() }}]</th>
                  <th scope="col" class="text-end">Product</th>
                </tr>
              </thead>
              <tbody>
                @for (t of e.terms; track $index) {
                  <tr>
                    <th scope="row">{{ $index }}</th>
                    <td class="text-end">{{ f(t.input) }}</td>
                    <td class="text-end">{{ f(t.weight) }}</td>
                    <td class="text-end">{{ f(t.product) }}</td>
                  </tr>
                }
              </tbody>
              <tfoot>
                <tr class="table-active fw-bold">
                  <th scope="row" colspan="3" class="text-warning-emphasis">Sum</th>
                  <td class="text-end text-warning-emphasis">{{ f(e.sum) }}</td>
                </tr>
                <tr class="table-active fw-bold">
                  <th scope="row" colspan="3" class="text-warning-emphasis">Bias b2[ {{ dimension() }} ]</th>
                  <td class="text-end text-warning-emphasis">{{ f(e.bias) }}</td>
                </tr>
                <tr class="table-active fw-bold">
                  <th scope="row" colspan="3" class="text-warning-emphasis">Sum + bias</th>
                  <td class="text-end text-warning-emphasis">{{ f(e.result.computed) }}</td>
                </tr>
              </tfoot>
            </table>
          </div>
          <div class="flex-column-18 min-w-0">
            <div class="table-responsive">
              <table class="table table-sm small w-auto mb-1 mt-3" data-testid="out-sources">
                <caption class="caption-top py-0">Where the weights and the bias come from</caption>
                <thead>
                  <tr>
                    <th scope="col">Formula</th>
                    <th scope="col">Tensor</th>
                  </tr>
                </thead>
                <tbody>
                  @for (s of sources(); track s.tensor) {
                    <tr>
                      <th scope="row" class="font-monospace">{{ s.term }}</th>
                      <td class="font-monospace text-highlight">{{ s.tensor }}</td>
                    </tr>
                  }
                </tbody>
              </table>
            </div>
            <p class="small tabular mb-0" data-testid="out-result">
              The model's value is <strong>{{ f(e.result.traced) }}</strong>.
            </p>
          </div>
        </div>
        @if (!e.result.matches) {
          <p class="small text-danger mb-1" role="alert">Warning: the two differ by more than {{ tolerance }}.</p>
        }
        <p class="small text-body-secondary mb-0">Shown values are rounded, so the last digit can differ.</p>
      } @else {
        <p class="small mb-0">The calculation is unavailable: the trace or the weights lack a needed value.</p>
      }
    </div>
  `,
})
export class FfnOutPanel {
   readonly dimension = input.required<number>();
   private readonly store = inject(ModelStore);
   protected readonly tolerance = CHECK_TOLERANCE;
   protected readonly f = fmt;

   protected readonly explanation = computed(() => {
      const config = this.store.model()?.config;
      const forward = this.store.forward();
      if (!config || !forward) return null;
      const weights = this.store.weights()?.tensors ?? [];
      return explainOutput(
         forward.trace, weights, config.dModel, config.feedForward, this.store.position(), this.dimension());
   });

   protected readonly sources = computed(() => {
      const d = this.dimension();
      return [
         { term: `w2[i][${d}]`, tensor: 'block0.ffn.w2' },
         { term: `b2[${d}]`, tensor: 'block0.ffn.b2' },
      ];
   });

   protected readonly formula = computed(() => {
      const p = this.store.position();
      const d = String.raw`\textcolor{orange}{${this.dimension()}}`;
      const last = (this.store.model()?.config.feedForward ?? 1) - 1;
      return String.raw`\htmlClass{text-secondary-accent}{\mathrm{block0.ffn.out}}[~${p}~][~${d}~] = \sum_{i=0}^{${last}} \mathrm{block0.ffn.act}[~${p}~][~i~] \times \mathrm{w2}[~i~][~${d}~] + \mathrm{b2}[~${d}~]`;
   });
}
