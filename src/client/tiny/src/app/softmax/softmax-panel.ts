import { ChangeDetectionStrategy, Component, computed, inject, input } from '@angular/core';
import { CHECK_TOLERANCE, fmt } from '../attention/score-explanation';
import { MathComponent } from '../math/math';
import { ModelStore } from '../state/model.store';
import { tokenLabel } from '../tensor-view';
import { explainSoftmax } from './softmax-explanation';

/** Calculation of one next-token probability, shown under the probabilities row in the pipeline. */
@Component({
   selector: 'app-softmax-panel',
   imports: [MathComponent],
   changeDetection: ChangeDetectionStrategy.OnPush,
   template: `
    <div class="border rounded p-2 mb-3" role="region" [attr.aria-label]="'How the probability of ' + name() + ' was calculated'">
      <h3 class="h6">How the probability of [ <span class="text-accent">{{ name() }}</span> ] was calculated</h3>
      @if (explanation(); as e) {
        <p class="small mb-1">
          Softmax uses the <code>logits</code> of position {{ position() }}: one score for each of the
          {{ e.terms.length }} characters.
        </p>
        <app-math [formula]="formula" [display]="true" />
        <div class="d-flex flex-wrap align-items-start column-gap-4">
          <ol class="small tabular mb-2 flex-column-18 min-w-0" data-testid="softmax-steps">
            <li>logit of {{ name() }} = {{ f(e.terms[token()].logit) }}</li>
            <li>minus the largest logit {{ f(e.largest) }} = {{ f(e.terms[token()].logit - e.largest) }}</li>
            <li>e to that power = {{ f(e.terms[token()].exponential) }}</li>
            <li>sum of this value for all {{ e.terms.length }} characters = {{ f(e.sum) }}</li>
            <li>
              {{ f(e.terms[token()].exponential) }} / {{ f(e.sum) }} = {{ p(e.result.computed) }}. The model's value is
              <strong>{{ p(e.result.traced) }}</strong>.
            </li>
          </ol>
          <div class="table-responsive scroll-box-20" tabindex="0" role="group" aria-label="All characters">
            <table class="table table-sm tabular small table-wider mb-1" data-testid="softmax-all">
              <thead>
                <tr>
                  <th scope="col">Character</th>
                  <th scope="col" class="text-end">logit</th>
                  <th scope="col" class="text-end">e^(logit − largest)</th>
                  <th scope="col" class="text-end">probability</th>
                </tr>
              </thead>
              <tbody>
                @for (t of e.terms; track $index) {
                  <tr [class.fw-bold]="$index === token()" [class.table-active]="$index === token()" [class.row-selected]="$index === token()" [attr.aria-current]="$index === token() ? 'true' : null">
                    <th scope="row">{{ label($index) }}</th>
                    <td class="text-end">{{ f(t.logit) }}</td>
                    <td class="text-end">{{ f(t.exponential) }}</td>
                    <td class="text-end">{{ p(t.probability) }}</td>
                  </tr>
                }
              </tbody>
              <tfoot>
                <tr>
                  <th scope="row">Total</th>
                  <td></td>
                  <td class="text-end">{{ f(e.sum) }}</td>
                  <td class="text-end">{{ p(e.total) }}</td>
                </tr>
              </tfoot>
            </table>
          </div>
        </div>
        @if (!e.result.matches) {
          <p class="small text-danger mb-1" role="alert">Warning: the two differ by more than {{ tolerance }}.</p>
        }
        <p class="small text-body-secondary mb-0 mt-3">
          Subtracting the largest logit keeps the numbers small and changes no probability. Softmax has no learned
          weights.
          <br>All probabilities are positive and add up to 1.
          <br />No temperature or top-k is used here; they apply only
          when generating.
          <br><br>Shown values are rounded.
        </p>
      } @else {
        <p class="small mb-0">The calculation is unavailable: the trace lacks a needed value.</p>
      }
    </div>
  `,
})
export class SoftmaxPanel {
   readonly token = input.required<number>();
   private readonly store = inject(ModelStore);
   protected readonly tolerance = CHECK_TOLERANCE;
   protected readonly f = fmt;
   protected readonly p = (value: number) => value.toFixed(4);
   protected readonly position = this.store.position;
   protected readonly formula = String.raw`\htmlClass{text-secondary-accent}{\mathrm{probability}}[~c~] = \frac{e^{\,\mathrm{logit}[c] - \mathrm{largest}}}{\sum_{j} e^{\,\mathrm{logit}[j] - \mathrm{largest}}}`;

   protected label(index: number): string {
      return tokenLabel(this.store.model()?.vocabulary[index] ?? String(index));
   }

   protected readonly name = computed(() => this.label(this.token()));

   protected readonly explanation = computed(() => {
      const size = this.store.model()?.vocabulary.length;
      const forward = this.store.forward();
      if (!size || !forward) return null;
      return explainSoftmax(forward.trace, size, this.store.position(), this.token());
   });
}
