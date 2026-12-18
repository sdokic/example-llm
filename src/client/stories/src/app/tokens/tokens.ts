import { ChangeDetectionStrategy, Component, effect, inject, signal, untracked } from '@angular/core';
import { ModelStore } from '../state/model.store';
import { TokenDetail } from './token-detail';
import { TokenInput } from './token-input';
import { TokenRow } from './token-row';
import { VocabularyStore } from './vocabulary.store';
import { VocabularyTable } from './vocabulary-table';
import { EXAMPLE_TEXTS, TokensStore } from './tokens.store';

type Section = 'text' | 'vocabulary';

/** The Tokens screen: how text is cut into tokens, and the whole vocabulary. Both open the same detail panel. */
@Component({
  selector: 'app-tokens',
  changeDetection: ChangeDetectionStrategy.OnPush,
  imports: [TokenInput, TokenRow, TokenDetail, VocabularyTable],
  template: `
    <h2 class="h4">Tokens</h2>
    <p class="text-body-secondary">
      The model never reads letters. It reads numbers: each token is a piece of text with an id. Common words are one
      token, rare words break into pieces.
    </p>

    <ul class="nav nav-pills mb-3" aria-label="Tokens sections">
      <li class="nav-item">
        <button
          type="button"
          class="nav-link"
          [class.active]="section() === 'text'"
          [attr.aria-current]="section() === 'text' ? 'true' : null"
          (click)="section.set('text')"
        >
          Your text
        </button>
      </li>
      <li class="nav-item">
        <button
          type="button"
          class="nav-link"
          [class.active]="section() === 'vocabulary'"
          [attr.aria-current]="section() === 'vocabulary' ? 'true' : null"
          (click)="section.set('vocabulary')"
        >
          Vocabulary
        </button>
      </li>
    </ul>

    @if (section() === 'text') {
      <app-token-input />
      <app-token-row />
    } @else {
      <app-vocabulary-table />
    }
    <app-token-detail />
  `,
})
export class Tokens {
  private readonly models = inject(ModelStore);
  private readonly tokens = inject(TokensStore);
  private readonly vocabulary = inject(VocabularyStore);

  protected readonly section = signal<Section>('text');

  constructor() {
    // The first time the API is ready: the example sentence in the box, and the first vocabulary page.
    effect(() => {
      if (!this.models.ready()) return;
      untracked(() => {
        this.tokens.start(EXAMPLE_TEXTS[0].text);
        this.vocabulary.start();
      });
    });
  }
}
