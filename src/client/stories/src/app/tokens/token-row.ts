import { ChangeDetectionStrategy, Component, computed, inject } from '@angular/core';
import { TokenInfo } from '../api/models';
import { TokenDetailStore } from './token-detail.store';
import { isPartial, visibleSpaces } from './token-format';
import { TokensStore } from './tokens.store';

interface Chip {
  token: TokenInfo;
  /** Position in the whole text, from 1. */
  number: number;
  label: string;
  partial: boolean;
  name: string;
}

@Component({
  selector: 'app-token-row',
  changeDetection: ChangeDetectionStrategy.OnPush,
  styleUrl: './token-row.css',
  template: `
    @switch (store.state()) {
      @case ('empty') {
        <p class="text-body-secondary" data-testid="tokens-empty">Type some text to see its tokens.</p>
      }
      @case ('failed') {
        @if (store.error(); as e) {
          <div class="alert alert-warning" role="alert" data-testid="tokens-error">
            {{ e }} <button type="button" class="btn btn-sm btn-primary ms-2" (click)="store.retry()">Retry</button>
          </div>
        }
      }
    }

    @if (store.result(); as r) {
      <p class="mb-2" data-testid="token-summary" [attr.aria-busy]="store.state() === 'loading'">
        <strong>{{ r.tokenCount.toLocaleString('en-US') }}</strong> tokens from
        <strong>{{ r.characters.toLocaleString('en-US') }}</strong> characters,
        <strong>{{ r.charactersPerToken.toFixed(2) }}</strong> characters per token.
        @if (store.roundTrip() === true) {
          <span class="text-body-secondary" data-testid="round-trip-ok">Decoded text equals the input.</span>
        }
      </p>
      @if (store.roundTrip() === false) {
        <div class="alert alert-danger py-2" role="alert" data-testid="round-trip-bad">
          The decoded text differs from the input. This should never happen.
        </div>
      }
      <p class="small text-body-secondary">
        A dot is a space. Tokens joined by an underline come from the same word piece: a merge never crosses the
        boundary between pieces.
      </p>
      <div class="chips" role="group" aria-label="Tokens" data-testid="chips">
        @for (group of groups(); track group.index) {
          <span class="piece" role="group" [attr.aria-label]="'word piece ' + (group.index + 1)">
            @for (c of group.chips; track c.number) {
              <button
                type="button"
                class="chip"
                [class.selected]="detail.selectedId() === c.token.id"
                [class.end]="c.token.isEnd"
                [attr.aria-pressed]="detail.selectedId() === c.token.id"
                [attr.aria-label]="c.name"
                (click)="detail.select(c.token, 'text')"
              >
                <span class="chip-text">{{ c.label }}</span>
                <span class="chip-id">{{ c.token.id }}</span>
                @if (c.token.isEnd) {
                  <span class="chip-tag">END</span>
                } @else if (c.partial) {
                  <span class="chip-tag">partial</span>
                }
              </button>
            }
          </span>
        }
      </div>
    }
  `,
})
export class TokenRow {
  protected readonly store = inject(TokensStore);
  protected readonly detail = inject(TokenDetailStore);

  /** Chips grouped by the pre-split piece the server reported. */
  protected readonly groups = computed(() => {
    const result = this.store.result();
    if (!result) return [];
    const groups: { index: number; chips: Chip[] }[] = [];
    result.tokens.forEach((token, i) => {
      const chip: Chip = {
        token,
        number: i + 1,
        label: visibleSpaces(token.display),
        partial: isPartial(token.bytes),
        name: `token ${i + 1}, text '${token.display}', id ${token.id}${token.isEnd ? ', end-of-story token' : ''}`,
      };
      const last = groups.at(-1);
      if (last && last.index === token.pieceIndex) last.chips.push(chip);
      else groups.push({ index: token.pieceIndex, chips: [chip] });
    });
    return groups;
  });
}
