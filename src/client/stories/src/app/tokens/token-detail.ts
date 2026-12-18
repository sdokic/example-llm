import { ChangeDetectionStrategy, Component, computed, inject } from '@angular/core';
import { VocabularyItem } from '../api/models';
import { TokenDetailStore } from './token-detail.store';
import { hex, isPartial, kindLabel, visibleSpaces } from './token-format';

@Component({
  selector: 'app-token-detail',
  changeDetection: ChangeDetectionStrategy.OnPush,
  template: `
    <section class="card card-body mt-3" aria-labelledby="detail-heading" data-testid="detail">
      <h3 id="detail-heading" class="h6">Token detail</h3>
      @if (view(); as v) {
        <dl class="row mb-2">
          <dt class="col-4 col-md-3">Id</dt>
          <dd class="col-8 col-md-9" data-testid="detail-id">{{ v.id }}</dd>
          <dt class="col-4 col-md-3">Text</dt>
          <dd class="col-8 col-md-9"><code data-testid="detail-text">{{ v.text }}</code></dd>
          <dt class="col-4 col-md-3">Bytes (hex)</dt>
          <dd class="col-8 col-md-9"><code data-testid="detail-hex">{{ v.hex }}</code></dd>
          <dt class="col-4 col-md-3">Length</dt>
          <dd class="col-8 col-md-9" data-testid="detail-length">{{ v.length }} byte{{ v.length === 1 ? '' : 's' }}</dd>
          <dt class="col-4 col-md-3">Kind</dt>
          <dd class="col-8 col-md-9" data-testid="detail-kind">{{ v.kind }}</dd>
        </dl>

        @if (v.leadingSpace) {
          <p class="small mb-2">This token starts with a space, shown as a dot. The space is part of the token.</p>
        }
        @if (v.isEnd) {
          <p class="mb-2" data-testid="detail-end">
            This is the end-of-story token. The model produces it when it decides the story is over, and generation
            stops there.
          </p>
        }
        @if (v.partial) {
          <p class="mb-2" data-testid="detail-partial">
            This token is part of a longer character: its bytes are not a complete character on their own. The
            character appears only when the neighbouring tokens that hold its other bytes are put together.
          </p>
        }
        @if (v.kind === 'Base byte' && !v.partial) {
          <p class="small mb-2">A base byte is one of the 256 possible byte values. Every text can be built from these.</p>
        }

        @if (v.isMerge) {
          <h4 class="h6 mt-2">Made from two smaller tokens</h4>
          @if (store.loadingParts()) {
            <p class="text-body-secondary" role="status">Loading the parts…</p>
          } @else if (store.partsError(); as e) {
            <p class="text-danger-emphasis" role="alert">{{ e }}</p>
          } @else {
            <ul class="list-unstyled mb-0" data-testid="detail-parts">
              @for (part of v.parts; track part.id) {
                <li class="mb-1">
                  <button type="button" class="btn btn-outline-secondary btn-sm" (click)="open(part)">
                    <code>{{ part.text }}</code> <span class="text-body-secondary">id {{ part.id }}</span>
                  </button>
                </li>
              }
            </ul>
            <p class="small text-body-secondary mt-2 mb-0">
              Select a part to see how it was made, down to single bytes.
            </p>
          }
        }
      } @else {
        <p class="text-body-secondary mb-0" data-testid="detail-empty">
          Select a token from the text or the vocabulary to see its details.
        </p>
      }
    </section>
  `,
})
export class TokenDetail {
  protected readonly store = inject(TokenDetailStore);

  protected readonly view = computed(() => {
    const d = this.store.detail();
    if (!d) return null;
    const parts = [d.left, d.right]
      .filter((p): p is VocabularyItem => p !== null)
      .map((p) => ({ id: p.id, text: visibleSpaces(p.display), item: p }));
    return {
      id: d.id,
      text: visibleSpaces(d.display),
      hex: hex(d.bytes),
      length: d.byteLength,
      kind: kindLabel(d.kind),
      isEnd: d.kind === 'end',
      isMerge: d.kind === 'merge',
      leadingSpace: d.display.startsWith(' '),
      partial: isPartial(d.bytes),
      parts,
    };
  });

  protected open(part: { item: VocabularyItem }): void {
    this.store.select(part.item, 'part');
  }
}
