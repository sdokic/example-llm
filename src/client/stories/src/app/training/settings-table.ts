import { ChangeDetectionStrategy, Component, computed, inject } from '@angular/core';
import { TrainingStore } from './training.store';

interface Setting {
   name: string;
   value: string;
   what: string;
}

const NOT_RECORDED = 'not recorded';
const n = (v: number) => v.toLocaleString('en-US');
const g = (v: number) => String(v);

/** The run options and the data, each with a sentence on what it does. A value the files do not hold says "not recorded". */
@Component({
   selector: 'app-settings-table',
   changeDetection: ChangeDetectionStrategy.OnPush,
   template: `
    @if (settings(); as s) {
      <section class="card card-body mb-3" aria-labelledby="settings-heading" data-testid="settings">
        <h3 id="settings-heading" class="h5">Settings and data</h3>
        <div class="table-responsive">
          <table class="table table-sm align-middle mb-3">
            <caption class="visually-hidden">Training settings and data</caption>
            <thead>
              <tr>
                <th scope="col">Setting</th>
                <th scope="col">Value</th>
                <th scope="col">What it does</th>
              </tr>
            </thead>
            <tbody>
              @for (row of s.settings; track row.name) {
                <tr>
                  <th scope="row">{{ row.name }}</th>
                  <td [class.text-body-secondary]="row.value === notRecorded" data-testid="setting-value">{{ row.value }}</td>
                  <td>{{ row.what }}</td>
                </tr>
              }
            </tbody>
          </table>
        </div>
        <h4 class="h6">The data</h4>
        <dl class="row mb-3">
          @for (row of s.data; track row.name) {
            <dt class="col-sm-4">{{ row.name }}</dt>
            <dd class="col-sm-8" [class.text-body-secondary]="row.value === notRecorded" data-testid="data-value">{{ row.value }}</dd>
          }
        </dl>
        <h4 class="h6">Reading the loss</h4>
        <p class="small mb-1">
          <strong>Loss</strong> is the average surprise of the model at the right next token: lower is better.
          <strong>Validation loss</strong> is the same measure on stories the model never trained on, so it shows how well
          it does on new text.
        </p>
        <p class="small mb-0">
          The validation line stays above the training line because the model is fitted to the training stories: it
          always knows them a little better than stories it has not seen.
        </p>
      </section>
    }
  `,
})
export class SettingsTable {
   private readonly store = inject(TrainingStore);
   protected readonly notRecorded = NOT_RECORDED;

   protected readonly settings = computed(() => {
      const r = this.store.run();
      if (!r) return null;
      const o = r.options;
      const count = (v: number | null | undefined) => (v === null || v === undefined ? NOT_RECORDED : n(v));
      return {
         settings: [
            { name: 'Seed', value: g(o.seed), what: 'Starts every random choice (initial weights, which windows are drawn), so the run can be repeated.' },
            { name: 'Steps', value: n(o.steps), what: 'How many times the weights were updated.' },
            { name: 'Batch', value: n(o.batch), what: 'Windows of text used for each update.' },
            { name: 'Peak learning rate', value: g(o.learningRate), what: 'The largest size of a weight update, reached at the end of the warm-up.' },
            { name: 'Warm-up steps', value: n(o.warmupSteps), what: 'Steps over which the learning rate rises from zero, so the first updates are gentle.' },
            { name: 'Final learning rate fraction', value: g(o.minLearningRateFraction), what: 'The learning rate decays (cosine) to this fraction of the peak at the last step.' },
            { name: 'Optimizer', value: `Adam (beta1 ${g(o.beta1)}, beta2 ${g(o.beta2)}, epsilon ${g(o.epsilon)})`, what: 'Updates each weight using running averages of its gradient and its square.' },
            { name: 'Gradient clip', value: o.clipNorm === 0 ? 'off' : g(o.clipNorm), what: 'Largest allowed size of the whole gradient; bigger ones are scaled down so one odd batch cannot wreck the weights.' },
            { name: 'Validation every', value: `${n(o.evalEvery)} steps (${n(o.evalWindows)} windows)`, what: 'How often, and on how much held-out text, the validation loss was measured.' },
         ] as Setting[],
         data: [
            { name: 'Training tokens', value: count(r.trainData?.tokens) },
            { name: 'Training stories', value: count(r.trainData?.stories) },
            { name: 'Validation tokens', value: count(r.validationData?.tokens) },
            { name: 'Validation stories', value: count(r.validationData?.stories) },
            { name: 'Tokenizer identity', value: r.tokenizerIdentity || NOT_RECORDED },
            { name: 'Parameters', value: n(r.parameterCount) },
            { name: 'Model', value: `${r.config.blocks} blocks, d_model ${r.config.dModel}, ${r.config.heads} heads, context ${r.config.context}, vocabulary ${n(r.config.vocab)}` },
         ],
      };
   });
}
