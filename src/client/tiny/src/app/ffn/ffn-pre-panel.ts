import { ChangeDetectionStrategy, Component, computed, inject, input } from '@angular/core';
import { CHECK_TOLERANCE, fmt } from '../attention/score-explanation';
import { MathComponent } from '../math/math';
import { ModelStore } from '../state/model.store';
import { explainNeuron } from './ffn-explanation';

/** Calculation of one block0.ffn.pre value, shown under its row in the pipeline. */
@Component({
   selector: 'app-ffn-pre-panel',
   imports: [MathComponent],
   changeDetection: ChangeDetectionStrategy.OnPush,
   template: `
    <div class="border rounded p-2 mb-3" role="region" [attr.aria-label]="'How block0.ffn.pre ' + neuron() + ' was calculated'">
      <h3 class="h6">How block0.ffn.pre [ <span class="text-accent">{{ neuron() }}</span> ] was calculated</h3>
      @if (explanation(); as e) {
        <app-math [formula]="formula()" [display]="true" />
        <div class="d-flex flex-wrap align-items-start column-gap-4">
          <div class="table-responsive">
            <table class="table table-sm tabular small table-wider mb-1">
              <thead>
                <tr>
                  <th scope="col">i</th>
                  <th scope="col" class="text-end">block0.ln2[ i ]</th>
                  <th scope="col" class="text-end">w1[ i ][ {{ neuron() }} ]</th>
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
              <tfoot data-testid="pre-sum">
                <tr class="table-active fw-bold">
                  <th scope="row" colspan="3" class="text-warning-emphasis">Sum</th>
                  <td class="text-end text-warning-emphasis" data-testid="pre-total" [attr.title]="e.sum">{{ f(e.sum) }}</td>
                </tr>
                <tr class="table-active fw-bold">
                  <th scope="row" colspan="3" class="text-warning-emphasis">Bias b1[ {{ neuron() }} ]</th>
                  <td class="text-end text-warning-emphasis" data-testid="pre-bias" [attr.title]="e.bias">{{ f(e.bias) }}</td>
                </tr>
                <tr class="table-active fw-bold">
                  <th scope="row" colspan="3" class="text-warning-emphasis">Sum + bias</th>
                  <td class="text-end text-warning-emphasis" data-testid="pre-result" [attr.title]="e.result.computed">{{ f(e.result.computed) }}</td>
                </tr>
              </tfoot>
            </table>
          </div>
          <div class="flex-column-18 min-w-0">
            <div class="table-responsive">
              <table class="table table-sm small w-auto mb-1" data-testid="pre-sources">
                <caption class="caption-top py-0 mt-3">Where the weights and the bias come from</caption>
                <thead>
                  <tr>
                    <th scope="col">Formula</th>
                    <th scope="col">Tensor</th>
                    <th scope="col">Stored in</th>
                  </tr>
                </thead>
                <tbody>
                  @for (s of sources(); track s.tensor) {
                    <tr>
                      <th scope="row" class="font-monospace">{{ s.term }}</th>
                      <td class="font-monospace text-highlight">{{ s.tensor }}</td>
                      <td>weights.json</td>
                    </tr>
                  }
                </tbody>
              </table>
            </div>
            <p class="small text-body-secondary mb-0">
              Both are learned in training and do not depend on your text.
              The <span class="fw-bold text-accent">block0.ln2</span> is computed from your text.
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
export class FfnPrePanel {
   readonly neuron = input.required<number>();
   private readonly store = inject(ModelStore);
   protected readonly tolerance = CHECK_TOLERANCE;
   protected readonly f = fmt;

   protected readonly explanation = computed(() => {
      const config = this.store.model()?.config;
      const forward = this.store.forward();
      if (!config || !forward) return null;
      const weights = this.store.weights()?.tensors ?? [];
      return explainNeuron(
         forward.trace, weights, config.dModel, config.feedForward, this.store.position(), this.neuron());
   });

   /** The stored tensors behind the formula. */
   protected readonly sources = computed(() => {
      const n = this.neuron();
      return [
         { term: `w1[i][${n}]`, tensor: 'block0.ffn.w1' },
         { term: `b1[${n}]`, tensor: 'block0.ffn.b1' },
      ];
   });

   protected readonly formula = computed(() => {
      const p = this.store.position();
      const n = String.raw`\textcolor{orange}{${this.neuron()}}`;
      const last = (this.store.model()?.config.dModel ?? 1) - 1;
      return String.raw`\htmlClass{text-secondary-accent}{\mathrm{block0.ffn.pre}}[~${p}~][~${n}~] = \sum_{i=0}^{${last}} \mathrm{block0.ln2}[~${p}~][~i~] \times \mathrm{w1}[~i~][~${n}~] + \mathrm{b1}[~${n}~]`;
   });
}
