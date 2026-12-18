import { Injectable, computed, inject, signal } from '@angular/core';
import { TokenInfo, VocabularyItem } from '../api/models';
import { StoriesApi } from '../api/stories-api.service';

/** Where the selection came from. A selection from the text is dropped when an edit removes the token. */
export type SelectionSource = 'text' | 'vocabulary' | 'part';

/** What the detail panel shows for one token. Parts are known only for learned tokens. */
export interface TokenDetail {
  id: number;
  display: string;
  bytes: number[];
  byteLength: number;
  kind: 'byte' | 'merge' | 'end';
  left: VocabularyItem | null;
  right: VocabularyItem | null;
}

@Injectable({ providedIn: 'root' })
export class TokenDetailStore {
  private readonly api = inject(StoriesApi);
  private controller: AbortController | null = null;
  private sequence = 0;

  readonly selectedId = signal<number | null>(null);
  readonly source = signal<SelectionSource>('text');
  readonly detail = signal<TokenDetail | null>(null);
  readonly loadingParts = signal(false);
  readonly partsError = signal<string | null>(null);

  readonly hasSelection = computed(() => this.selectedId() !== null);

  /** Selects a token seen in the text, in the vocabulary or as a part of another token. */
  select(token: TokenInfo | VocabularyItem, source: SelectionSource): void {
    this.selectedId.set(token.id);
    this.source.set(source);
    const base: TokenDetail = {
      id: token.id,
      display: token.display,
      bytes: token.bytes,
      byteLength: token.byteLength,
      kind: token.kind,
      left: null,
      right: null,
    };
    this.detail.set(base);
    this.partsError.set(null);
    this.controller?.abort();
    this.controller = null;
    const mine = ++this.sequence;
    // Byte and end tokens have no parts; for a learned token the two parts come from the vocabulary.
    if (token.kind === 'merge') void this.loadParts(base, mine);
    else this.loadingParts.set(false);
  }

  clear(): void {
    this.controller?.abort();
    this.controller = null;
    this.sequence++;
    this.selectedId.set(null);
    this.detail.set(null);
    this.loadingParts.set(false);
  }

  /** After the text changed: keep the selection if its token is still there, otherwise clear it. */
  clearIfNotIn(ids: number[] | null, source: SelectionSource): void {
    const id = this.selectedId();
    if (id === null || this.source() !== source) return;
    if (ids === null || !ids.includes(id)) this.clear();
  }

  private async loadParts(base: TokenDetail, mine: number): Promise<void> {
    const controller = new AbortController();
    this.controller = controller;
    this.loadingParts.set(true);
    try {
      const self = await this.item(base.id, controller.signal);
      const [left, right] = await Promise.all([
        self?.left == null ? null : this.item(self.left, controller.signal),
        self?.right == null ? null : this.item(self.right, controller.signal),
      ]);
      if (mine !== this.sequence) return;
      this.detail.set({ ...base, left, right });
    } catch (e) {
      if (mine !== this.sequence || controller.signal.aborted) return;
      this.partsError.set(e instanceof Error ? e.message : 'The parts could not be loaded.');
    } finally {
      if (mine === this.sequence) this.loadingParts.set(false);
    }
  }

  /** Asks for one token by exact id; `query` also matches text, so the right item is picked by id. */
  private async item(id: number, signal: AbortSignal): Promise<VocabularyItem | null> {
    const page = await this.api.vocabulary({ offset: 0, limit: 200, query: String(id) }, signal);
    return page.items.find((i) => i.id === id) ?? null;
  }
}
