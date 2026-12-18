import { ChangeDetectionStrategy, Component, computed, effect, inject, untracked } from '@angular/core';
import { NextCandidate } from '../api/models';
import { CandidateBars } from '../bars/candidate-bars';
import { ModelStore } from '../state/model.store';
import { CANDIDATE_CHOICES, NextStore } from './next.store';

/** Next token: what the model thinks comes next after any text, and a way to build a story by picking tokens. */
@Component({
  selector: 'app-next',
  changeDetection: ChangeDetectionStrategy.OnPush,
  imports: [CandidateBars],
  templateUrl: './next.html',
})
export class Next {
  protected readonly store = inject(NextStore);
  protected readonly models = inject(ModelStore);
  protected readonly choices = CANDIDATE_CHOICES;

  /** The offered numbers of candidates that the API allows. */
  protected readonly allowedChoices = computed(() => {
    const l = this.store.limits();
    return l ? this.choices.filter((n) => n >= l.candidates.min && n <= l.candidates.max) : this.choices;
  });

  protected readonly locked = computed(() => !this.models.ready());
  protected readonly entropyText = computed(() => {
    const r = this.store.response();
    return r ? r.entropyBits.toFixed(2) : null;
  });

  constructor() {
    effect(() => {
      if (this.models.ready()) untracked(() => this.store.start());
    });
  }

  protected set(name: 'temperature' | 'topK' | 'candidates' | 'seed', event: Event): void {
    this.store.setSetting(name, (event.target as HTMLInputElement | HTMLSelectElement).value);
  }

  protected pick(candidate: NextCandidate): void {
    this.store.pick(candidate);
  }
}
