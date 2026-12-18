import { ChangeDetectionStrategy, Component, computed, inject, input } from '@angular/core';
import { CHECK_TOLERANCE, fmt } from '../attention/score-explanation';
import { MathComponent } from '../math/math';
import { ModelStore } from '../state/model.store';
import { tokenLabel } from '../tensor-view';
import { explainLogit } from './logits-explanation';

/** Calculation of one logit, shown under the logits row in the pipeline. */
@Component({
   selector: 'app-logit-panel',
   imports: [MathComponent],
   changeDetection: ChangeDetectionStrategy.OnPush,
   template: `
    <div class="border rounded p-2 mb-3" role="region" [attr.aria-label]="'How the logit of ' + name() + ' was calculated'">
      <h3 class="h6">How the logit of [ <span class="text-accent">{{ name() }}</span> ] was calculated</h3>
      @if (explanation(); as e) {
        <p class="small mb-1">
          The inputs are <code>ln_f</code> at position {{ position() }}. The weights are row {{ token() }} of
          <code>tok_emb</code>, the embedding of {{ name() }}.
        </p>
        <app-math [formula]="formula()" [display]="true" />
        <div class="table-responsive">
          <table class="table table-sm tabular small table-wider mb-1" data-testid="logit-terms">
            <thead>
              <tr>
                <th scope="col">d</th>
                <th scope="col" class="text-end">ln_f[ d ]</th>
                <th scope="col" class="text-end">tok_emb[ {{ token() }} ][ d ]</th>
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
                <th scope="row" colspan="3" class="text-warning-emphasis">Sum of products</th>
                <td class="text-end text-warning-emphasis">{{ f(e.sum) }}</td>
              </tr>
            </tfoot>
          </table>
        </div>
        <p class="small tabular mb-1" data-testid="logit-result">
          The model's logit is <strong>{{ f(e.result.traced) }}</strong>.
        </p>
        @if (!e.result.matches) {
          <p class="small text-danger mb-1" role="alert">Warning: the two differ by more than {{ tolerance }}.</p>
        }
        <p class="small text-body-secondary mb-0">
          There is no bias. <code>tok_emb</code> is the same table that turned the input characters into vectors.
          Shown values are rounded, so the last digit can differ.
        </p>
      } @else {
        <p class="small mb-0">The calculation is unavailable: the trace or the weights lack a needed value.</p>
      }
    </div>
  `,
})
export class LogitPanel {
   readonly token = input.required<number>();
   private readonly store = inject(ModelStore);
   protected readonly tolerance = CHECK_TOLERANCE;
   protected readonly f = fmt;
   protected readonly position = this.store.position;
   protected readonly name = computed(() =>
      tokenLabel(this.store.model()?.vocabulary[this.token()] ?? String(this.token())));

   protected readonly explanation = computed(() => {
      const model = this.store.model();
      const forward = this.store.forward();
      if (!model || !forward) return null;
      const weights = this.store.weights()?.tensors ?? [];
      return explainLogit(
         forward.trace, weights, model.config.dModel, model.vocabulary.length, this.store.position(), this.token());
   });

   protected readonly formula = computed(() => {
      const p = this.store.position();
      const c = String.raw`\textcolor{orange}{${this.token()}}`;
      const last = (this.store.model()?.config.dModel ?? 1) - 1;
      return String.raw`\htmlClass{text-secondary-accent}{\mathrm{logit}}[~${p}~][~${c}~] = \sum_{d=0}^{${last}} \mathrm{ln\_f}[~${p}~][~d~] \times \mathrm{tok\_emb}[~${c}~][~d~]`;
   });
}
