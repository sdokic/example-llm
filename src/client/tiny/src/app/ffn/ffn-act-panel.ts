import { ChangeDetectionStrategy, Component, computed, inject, input } from '@angular/core';
import { CHECK_TOLERANCE, fmt } from '../attention/score-explanation';
import { MathComponent } from '../math/math';
import { ModelStore } from '../state/model.store';
import { gelu } from './ffn-explanation';

/** Calculation of one block0.ffn.act value (GELU of the pre value), shown under its row in the pipeline. */
@Component({
   selector: 'app-ffn-act-panel',
   imports: [MathComponent],
   changeDetection: ChangeDetectionStrategy.OnPush,
   template: `
    <div class="border rounded p-2 mb-3" role="region" [attr.aria-label]="'How block0.ffn.act ' + neuron() + ' was calculated'">
      <h3 class="h6">How block0.ffn.act [ <span class="text-accent">{{ neuron() }}</span> ] was calculated</h3>
      @if (steps(); as s) {
        <p class="small mb-1">
          The input x is <code>block0.ffn.pre</code> {{ neuron() }}. GELU works on this one number: there are no
          weights, and the other neurons are not used.
        </p>
        <app-math [formula]="formula" [display]="true" />
        <ol class="small tabular mb-1" data-testid="act-steps">
          <li>x = {{ f(s.x) }}</li>
          <li>x + 0.044715 × x³ = {{ f(s.curved) }}</li>
          <li>times √(2/π) = {{ f(s.scaled) }}</li>
          <li>tanh of that = {{ f(s.tanh) }}</li>
          <li>
            x / 2 × (1 + tanh) = {{ f(s.x / 2) }} × {{ f(1 + s.tanh) }}. The model's value is
            <strong>{{ f(s.traced) }}</strong>.
          </li>
        </ol>
        @if (!s.matches) {
          <p class="small text-danger mb-1" role="alert">Warning: the two differ by more than {{ tolerance }}.</p>
        }
        <p class="small text-body-secondary mb-0">Shown values are rounded, so the last digit can differ.</p>
      } @else {
        <p class="small mb-0">The calculation is unavailable: the trace lacks a needed value.</p>
      }
    </div>
  `,
})
export class FfnActPanel {
   readonly neuron = input.required<number>();
   private readonly store = inject(ModelStore);
   protected readonly tolerance = CHECK_TOLERANCE;
   protected readonly f = fmt;
   protected readonly formula = String.raw`\mathrm{GELU}(x) = \tfrac{x}{2}\left(1 + \tanh\left(\sqrt{2/\pi}\,(x + 0.044715\,x^3)\right)\right)`;

   protected readonly steps = computed(() => {
      const hidden = this.store.model()?.config.feedForward ?? 0;
      const n = this.neuron();
      if (n < 0 || n >= hidden) return null;
      const at = this.store.position() * hidden + n;
      const value = (name: string) => this.store.forward()?.trace.find((t) => t.name === name)?.values[at];
      const x = value('block0.ffn.pre');
      const traced = value('block0.ffn.act');
      if (x === undefined || traced === undefined) return null;
      const curved = x + 0.044715 * x * x * x;
      const scaled = Math.sqrt(2 / Math.PI) * curved;
      return {
         x,
         curved,
         scaled,
         tanh: Math.tanh(scaled),
         traced,
         matches: Math.abs(gelu(x) - traced) <= CHECK_TOLERANCE,
      };
   });
}
