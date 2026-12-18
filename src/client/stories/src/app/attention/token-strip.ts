import { ChangeDetectionStrategy, Component, inject } from '@angular/core';
import { visibleSpaces } from '../tokens/token-format';
import { AttentionStore } from './attention.store';

/** The tokens of the text in a row. Selecting one picks the row to follow in every head. */
@Component({
  selector: 'app-token-strip',
  changeDetection: ChangeDetectionStrategy.OnPush,
  styles: `
    .chip {
      font: inherit;
      font-family: var(--bs-font-monospace);
      color: var(--bs-body-color);
      background: var(--bs-tertiary-bg);
      border: 1px solid var(--st-prompt-border);
      border-radius: 0.3rem;
      padding: 0.1rem 0.4rem;
      white-space: pre;
    }
    .chip.selected {
      border: 3px solid var(--st-story-border);
      padding: calc(0.1rem - 2px) calc(0.4rem - 2px);
      font-weight: 600;
    }
  `,
  template: `
    @if (store.tokens().length > 0) {
      <div class="d-flex flex-wrap gap-1 mb-2" role="group" aria-label="Tokens of the text. Select one to follow its row in every head." data-testid="token-strip">
        @for (token of store.tokens(); track $index) {
          <button
            type="button"
            class="chip"
            [class.selected]="store.selectedRow() === $index"
            [attr.aria-pressed]="store.selectedRow() === $index"
            [attr.aria-label]="'token ' + ($index + 1) + ', ' + token.display"
            (click)="store.selectRow(store.selectedRow() === $index ? null : $index)"
          >
            {{ visible(token.display) }}
          </button>
        }
      </div>
    }
  `,
})
export class TokenStrip {
  protected readonly store = inject(AttentionStore);
  protected readonly visible = visibleSpaces;
}
