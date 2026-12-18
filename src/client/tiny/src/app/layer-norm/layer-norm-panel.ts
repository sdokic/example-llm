import { ChangeDetectionStrategy, Component, computed, inject, input } from '@angular/core';
import { CHECK_TOLERANCE, fmt } from '../attention/score-explanation';
import { LAYER_NORM_EPSILON, explainLayerNorm } from '../logits/logits-explanation';
import { MathComponent } from '../math/math';
import { ModelStore } from '../state/model.store';

export type LayerNormOutput = 'block0.ln1' | 'block0.ln2' | 'ln_f';

const INPUTS: Record<LayerNormOutput, string> = {
   'block0.ln1': 'embedding_sum',
   'block0.ln2': 'block0.resid1',
   ln_f: 'block0.resid2',
};

const FORMULA_NAMES: Record<LayerNormOutput, string> = {
   'block0.ln1': 'block0.ln1',
   'block0.ln2': 'block0.ln2',
   ln_f: String.raw`ln\_f`,
};

/** Calculation of one LayerNorm 1, LayerNorm 2 or final norm value, shown under its row in the pipeline. */
@Component({
   selector: 'app-layer-norm-panel',
   imports: [MathComponent],
   changeDetection: ChangeDetectionStrategy.OnPush,
   template: `
    <div class="border rounded p-2 mb-3" role="region" [attr.aria-label]="'How ' + output() + ' ' + dimension() + ' was calculated'">
      <h3 class="h6">How <span class="fw-bold text-accent font-monospace">{{ output() }}</span> [ <span class="text-accent">{{ dimension() }}</span> ] was calculated</h3>
      @if (explanation(); as e) {
        <p class="small mb-1">
          The input x is the <code class="fs-6">{{ source() }}</code> vector of position {{ position() }}. The mean and the variance
          use all of its values.
        </p>
        <app-math [formula]="formula()" [display]="true" />
        <div class="d-flex flex-wrap align-items-start column-gap-4">
          <div class="table-responsive">
            <table class="table table-sm tabular small w-auto mb-1" data-testid="ln-input">
              <thead>
                <tr>
                  <th scope="col">i</th>
                  <th scope="col" class="text-end">x[ i ]</th>
                  <th scope="col" class="text-end">x[ i ] − μ</th>
                  <th scope="col" class="text-end">squared</th>
                </tr>
              </thead>
              <tbody>
                @for (x of e.input; track $index) {
                  <tr [class.fw-bold]="$index === dimension()" [class.table-active]="$index === dimension()" [class.row-selected]="$index === dimension()" [attr.aria-current]="$index === dimension() ? 'true' : null">
                    <th scope="row">{{ $index }}</th>
                    <td class="text-end">{{ f(x) }}</td>
                    <td class="text-end">{{ f(x - e.mean) }}</td>
                    <td class="text-end">{{ f((x - e.mean) * (x - e.mean)) }}</td>
                  </tr>
                }
              </tbody>
            </table>
          </div>
          <div class="flex-column-18 min-w-0">
            <ol class="small tabular mb-2" data-testid="ln-steps">
              <li>mean μ of x = {{ f(e.mean) }}</li>
              <li>variance σ² = sum of the squares / {{ e.input.length }} = {{ f(e.variance) }}</li>
              <li>x[ {{ dimension() }} ] − μ = {{ f(e.centered) }}</li>
              <li>divided by √(σ² + {{ epsilon }}) = {{ f(e.normalized) }}</li>
              <li>times gain {{ f(e.gain) }} = {{ f(e.normalized * e.gain) }}</li>
              <li>
                plus bias {{ f(e.bias) }}. The model's value is
                <strong>{{ f(e.result.traced) }}</strong>.
              </li>
            </ol>
            <div class="table-responsive">
              <table class="table table-sm small w-auto mb-1" data-testid="ln-sources">
                <caption class="caption-top py-0 mt-1 text-accent">Where the gain and the bias come from?</caption>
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
                      <td class="font-monospace">{{ s.tensor }}</td>
                      <td>weights.json</td>
                    </tr>
                  }
                </tbody>
              </table>
            </div>

          </div>
        </div>
        @if (!e.result.matches) {
          <p class="small text-danger mb-1" role="alert">Warning: the two differ by more than {{ tolerance }}.</p>
        }
         <p class="small text-body-secondary mb-0 mt-3">
              <b>Gain</b> and <b>bias</b> are learned in training and do not depend on your text.<br>
              The <span class="fw-bold text-accent">mean</span> and the <span class="fw-bold text-accent">variance</span> are
              computed from your text.
            </p>
        <p class="small text-body-secondary mb-2 mt-2">
          Before <b>gain</b> and <b>bias</b> the normalized <b>vector</b> has zero <span class="fw-bold text-accent">mean</span>
          and (almost exactly) unit <span class="fw-bold text-accent">variance</span>, so
          {{ output() }} itself need not. Shown values are rounded.
        </p>
        @if (output() === 'ln_f') {
          <p class="small text-body-secondary mb-0 mt-1">
            Next, each logit is the dot product of <code>ln_f</code> with one character's row of <code>tok_emb</code>.
          </p>
        }
        @if (output() === 'block0.ln2') {
          <p class="small text-body-secondary mb-0 mt-1">
            <span class="fw-bold text-accent font-monospace">LayerNorm 2</span> changes only the copy sent to
            the feed-forward network: Residual 2 adds the feed-forward output
            to
            <span class="fw-bold text-highlight font-monospace text-size-100">block0.resid1</span>,
            not to <span class="fw-bold text-highlight font-monospace text-size-100">block0.ln2</span>.
          </p>
        }
      } @else {
        <p class="small mb-0">The calculation is unavailable: the trace or the weights lack a needed value.</p>
      }
    </div>
  `,
})
export class LayerNormPanel {
   readonly output = input.required<LayerNormOutput>();
   readonly dimension = input.required<number>();
   protected readonly source = computed(() => INPUTS[this.output()]);
   private readonly store = inject(ModelStore);
   protected readonly tolerance = CHECK_TOLERANCE;
   protected readonly epsilon = LAYER_NORM_EPSILON;
   protected readonly f = fmt;
   protected readonly position = this.store.position;

   protected readonly explanation = computed(() => {
      const dModel = this.store.model()?.config.dModel;
      const forward = this.store.forward();
      if (!dModel || !forward) return null;
      const weights = this.store.weights()?.tensors ?? [];
      return explainLayerNorm(
         forward.trace, weights, this.source(), this.output(), dModel, this.store.position(), this.dimension());
   });

   /** The stored tensors behind the formula. */
   protected readonly sources = computed(() => {
      const d = this.dimension();
      return [
         { term: `gain[${d}]`, tensor: `${this.output()}.gain` },
         { term: `bias[${d}]`, tensor: `${this.output()}.bias` },
      ];
   });

   protected readonly formula = computed(() => {
      const p = this.store.position();
      const d = String.raw`\textcolor{orange}{${this.dimension()}}`;
      return String.raw`\htmlClass{text-secondary-accent}{\mathrm{${FORMULA_NAMES[this.output()]}}}[~${p}~][~${d}~] = \frac{x[~${d}~] - \mu}{\sqrt{\sigma^2 + \epsilon}} \times \mathrm{gain}[~${d}~] + \mathrm{bias}[~${d}~]`;
   });
}
