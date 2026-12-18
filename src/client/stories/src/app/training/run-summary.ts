import { ChangeDetectionStrategy, Component, computed, inject } from '@angular/core';
import { TrainingStore } from './training.store';

const n = (v: number) => v.toLocaleString('en-US');

/** The plain facts of the run, all from the response. */
@Component({
  selector: 'app-run-summary',
  changeDetection: ChangeDetectionStrategy.OnPush,
  template: `
    @if (facts(); as f) {
      <section class="card card-body mb-3" aria-labelledby="summary-heading" data-testid="run-summary">
        <h3 id="summary-heading" class="h5">The run in numbers</h3>
        <ul class="mb-2" data-testid="summary-list">
          <li><strong>{{ f.parameters }}</strong> parameters</li>
          <li><strong>{{ f.steps }}</strong> training steps of {{ f.batch }} windows each</li>
          <li>
            <strong>{{ f.tokens }}</strong> tokens seen@if (f.passes) {
              (about {{ f.passes }} passes over the {{ f.sliceTokens }}-token training slice)}
          </li>
          <li>
            <strong>{{ f.minutes }}</strong> of training time (elapsed time recorded in the checkpoint)
          </li>
          <li>
            final validation loss <strong data-testid="final-validation">{{ f.finalValidation }}</strong>, against
            <strong>{{ f.uniform }}</strong> for a model that guesses at random
          </li>
        </ul>
        <p class="mb-1" data-testid="perplexity">
          <strong>Perplexity</strong> is the exponential of the loss. A perplexity of {{ f.finalPerplexity }} means the
          model is as unsure as if it were choosing among about {{ f.finalPerplexity }} equally likely tokens at each
          step.
        </p>
        <p class="mb-0" data-testid="comparison">
          Random guess: {{ f.uniformPerplexity }}. This model: about {{ f.finalPerplexity }}.
        </p>
      </section>
    }
  `,
})
export class RunSummary {
  private readonly store = inject(TrainingStore);

  protected readonly facts = computed(() => {
    const r = this.store.run();
    if (!r) return null;
    const million = (r.tokensSeen / 1_000_000).toFixed(1);
    const sliceTokens = r.trainData?.tokens ?? null;
    return {
      parameters: n(r.parameterCount),
      steps: n(r.step),
      batch: n(r.options.batch),
      tokens: `${million} million`,
      sliceTokens: sliceTokens === null ? null : n(sliceTokens),
      passes: sliceTokens === null || sliceTokens === 0 ? null : (r.tokensSeen / sliceTokens).toFixed(1),
      minutes: `${(r.elapsedSeconds / 60).toFixed(0)} minutes`,
      finalValidation: r.finalValidationLoss.toFixed(2),
      uniform: r.uniformLoss.toFixed(2),
      finalPerplexity: r.finalPerplexity.toFixed(r.finalPerplexity < 100 ? 1 : 0),
      uniformPerplexity: n(r.uniformPerplexity),
    };
  });
}
