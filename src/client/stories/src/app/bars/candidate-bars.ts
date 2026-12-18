import { ChangeDetectionStrategy, Component, computed, input, output } from '@angular/core';
import { isPartial, visibleSpaces } from '../tokens/token-format';

/** What a bar row needs. Both the next-token response and a generation step fit this shape. */
export interface BarItem {
  tokenId: number;
  display: string;
  probability: number;
  keptByTopK: boolean;
  /** Byte values, when known, so a token that is half of a character can be labelled. */
  bytes?: number[];
}

/** A probability as text. Bars never carry the value alone. */
export function percent(p: number): string {
  if (p > 0 && p < 0.0001) return '<0.01%';
  return `${(p * 100).toFixed(2)}%`;
}

/**
 * The same list of candidates in Next token and in the generation timeline: the token as text and id, a bar, and
 * the value as text. Tokens that top-k left out say so in words, the marked token says "chosen" or "drawn".
 */
@Component({
  selector: 'app-candidate-bars',
  changeDetection: ChangeDetectionStrategy.OnPush,
  styleUrl: './candidate-bars.css',
  template: `
    <ul class="bars list-unstyled mb-0" [class.compact]="compact()" [attr.aria-label]="label()">
      @for (row of rows(); track row.item.tokenId) {
        <li class="bar-row" [class.excluded]="!row.item.keptByTopK" [class.marked]="row.marked" data-testid="bar-row">
          <span class="bar-token">
            <code class="bar-text">{{ row.text }}</code>
            <span class="bar-id">id {{ row.item.tokenId }}</span>
            @if (row.marked) {
              <span class="bar-tag" data-testid="marked">{{ markLabel() }}</span>
            }
            @if (row.partial) {
              <span class="bar-tag">part of a character</span>
            }
            @if (!row.item.keptByTopK) {
              <span class="bar-tag" data-testid="excluded">excluded by top-k</span>
            }
          </span>
          <span class="bar-track" aria-hidden="true">
            <span class="bar-fill" [style.width.%]="row.width"></span>
          </span>
          <span class="bar-value" data-testid="bar-value">{{ row.value }}</span>
          @if (pickable()) {
            <button
              type="button"
              class="btn btn-outline-secondary btn-sm bar-pick"
              [disabled]="disabled()"
              [attr.aria-label]="'Pick token ' + row.text + ', id ' + row.item.tokenId"
              (click)="picked.emit(row.item)"
            >
              Pick this token
            </button>
          }
        </li>
      }
      @if (other() !== null) {
        <li class="bar-row other" data-testid="other-row">
          <span class="bar-token">
            <span class="bar-text">other tokens</span>
            <span class="bar-id">all the rest of the vocabulary</span>
          </span>
          <span class="bar-track" aria-hidden="true">
            <span class="bar-fill" [style.width.%]="otherWidth()"></span>
          </span>
          <span class="bar-value" data-testid="other-value">{{ otherValue() }}</span>
        </li>
      }
    </ul>
  `,
})
export class CandidateBars {
  readonly items = input.required<BarItem[]>();
  /** Probability of the tokens that are not listed; null hides the row. */
  readonly other = input<number | null>(null);
  /** The token to mark (the one that was chosen or drawn). */
  readonly markedId = input<number | null>(null);
  readonly markLabel = input('chosen');
  readonly pickable = input(false);
  readonly disabled = input(false);
  readonly compact = input(false);
  readonly label = input('Candidate tokens');

  readonly picked = output<BarItem>();

  protected readonly rows = computed(() =>
    this.items().map((item) => ({
      item,
      text: visibleSpaces(item.display),
      width: item.probability * 100,
      value: percent(item.probability),
      marked: item.tokenId === this.markedId(),
      partial: item.bytes ? isPartial(item.bytes) : false,
    })),
  );

  protected readonly otherWidth = computed(() => (this.other() ?? 0) * 100);
  protected readonly otherValue = computed(() => percent(this.other() ?? 0));
}
