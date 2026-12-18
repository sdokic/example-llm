import { ChangeDetectionStrategy, Component, computed, inject } from '@angular/core';
import { ModelStore } from '../state/model.store';
import { EXAMPLE_TEXTS, TokensStore } from './tokens.store';

@Component({
  selector: 'app-token-input',
  changeDetection: ChangeDetectionStrategy.OnPush,
  template: `
    <div class="mb-2">
      <label for="token-text" class="form-label fw-semibold">Text to cut into tokens</label>
      <textarea
        id="token-text"
        class="form-control"
        rows="3"
        [class.is-invalid]="store.tooLong() || store.fieldError()"
        [value]="store.text()"
        [disabled]="!models.ready()"
        aria-describedby="token-count"
        [attr.aria-invalid]="store.tooLong() || store.fieldError() ? 'true' : null"
        (input)="store.setText($any($event.target).value)"
      ></textarea>
      <div
        id="token-count"
        class="small mt-1"
        [class.text-danger-emphasis]="store.tooLong()"
        [class.text-body-secondary]="!store.tooLong()"
        data-testid="token-count"
      >
        {{ store.text().length.toLocaleString('en-US') }}
        @if (store.maxChars(); as max) {
          / {{ max.toLocaleString('en-US') }}
        }
        characters
        @if (store.tooLong()) {
          <strong> - too long. Nothing is sent until the text is shorter.</strong>
        }
      </div>
      @if (store.fieldError(); as e) {
        <div class="text-danger-emphasis small" data-testid="token-field-error">{{ e }}</div>
      }
    </div>
    <div class="mb-3" role="group" aria-label="Example texts">
      <span class="small text-body-secondary me-2">Examples:</span>
      @for (e of examples; track e.label) {
        <button
          type="button"
          class="btn btn-outline-secondary btn-sm me-1 mb-1"
          [disabled]="!models.ready()"
          (click)="store.setText(e.text)"
        >
          {{ e.label }}
        </button>
      }
    </div>
  `,
})
export class TokenInput {
  protected readonly store = inject(TokensStore);
  protected readonly models = inject(ModelStore);
  protected readonly examples = EXAMPLE_TEXTS;
  protected readonly ready = computed(() => this.models.ready());
}
