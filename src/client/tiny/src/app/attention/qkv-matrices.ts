import {
  ChangeDetectionStrategy,
  Component,
  ElementRef,
  ViewEncapsulation,
  computed,
  inject,
  linkedSignal,
  signal,
} from '@angular/core';
import { ModelStore } from '../state/model.store';
import { MathComponent } from '../math/math';
import { tokenLabel } from '../tensor-view';
import { explainQkv } from './qkv-explanation';
import { QKV_TABS, QkvKind, headGroups, headOfColumn, maxAbs, tintStrength } from './qkv-layout';
import { CHECK_TOLERANCE, fmt } from './score-explanation';

interface CellPosition {
  readonly row: number;
  readonly col: number;
}

/** Card with Q, K and V tabs: one row per token, one column per model dimension, grouped by head. */
@Component({
  selector: 'app-qkv-matrices',
  imports: [MathComponent],
  templateUrl: './qkv-matrices.html',
  changeDetection: ChangeDetectionStrategy.OnPush,
  // Not encapsulated so the theme selector can reach it; the styles ship in this lazy chunk, not the initial bundle.
  encapsulation: ViewEncapsulation.None,
  styles: `
/* Q/K/V matrices (case 034). Two head hues; strength --s is 0..100. Head membership is also stated by the band text and a separator. */
.qkv { --qkv-h0: #2f6fdf; --qkv-h1: #8a3fd1; }
[data-bs-theme='dark'] .qkv { --qkv-h0: #5b93f0; --qkv-h1: #b074ee; }
.qkv-h0 { --hue: var(--qkv-h0); }
.qkv-h1 { --hue: var(--qkv-h1); }
.qkv-band { color: var(--hue); background: color-mix(in srgb, var(--hue) 14%, transparent); font-weight: 600; }
.qkv-cell { background: color-mix(in srgb, var(--hue) calc(var(--s, 0) * 0.5%), transparent); }
.qkv-sep { border-left: 2px solid var(--bs-border-color); }
.qkv-label { position: sticky; left: 0; background: var(--bs-body-bg); z-index: 1; white-space: nowrap; }
/* Yellow on dark; a darker amber on light, where plain yellow cannot be read. */
.qkv-row-selected .qkv-label button { font-weight: 700; text-decoration: underline; }
.qkv-row-selected .qkv-cell { outline: 1px solid var(--bs-primary); outline-offset: -1px; }
.qkv-cell button { color: inherit; font: inherit; background: none; border: 0; padding: 0 0.15rem; }
.qkv-cell button[aria-pressed='true'] { font-weight: 700; text-decoration: underline; outline: 2px solid var(--bs-body-color); }
.qkv-cell button:focus-visible { outline: 2px solid var(--bs-primary); outline-offset: 2px; }
@media (forced-colors: active) {
  .qkv-cell, .qkv-band { background: Canvas; }
  .qkv-band { color: CanvasText; border-bottom: 1px solid CanvasText; }
}
`,
})
export class QkvMatrices {
  protected readonly store = inject(ModelStore);
  protected readonly tabs = QKV_TABS;
  protected readonly kind = signal<QkvKind>('q');

  protected readonly tab = computed(() => QKV_TABS.find((t) => t.kind === this.kind())!);
  protected readonly labels = computed(() => (this.store.forward()?.tokenTexts ?? []).map(tokenLabel));
  protected readonly headSize = computed(() => this.store.model()?.config.headSize ?? 0);
  protected readonly dModel = computed(() => this.store.model()?.config.dModel ?? 0);
  protected readonly groups = computed(() => headGroups(this.dModel(), this.headSize()));
  protected readonly columns = computed(() => Array.from({ length: this.dModel() }, (_, c) => c));

  /** The traced tensor of the selected tab, or null when the trace does not have it. */
  protected readonly values = computed<readonly number[] | null>(() => {
    const f = this.store.forward();
    return f?.trace.find((t) => t.name === `block0.attn.${this.kind()}`)?.values ?? null;
  });
  protected readonly rows = computed(() => {
    const v = this.values();
    const d = this.dModel();
    const n = this.store.forward()?.tokens.length ?? 0;
    if (!v || d <= 0) return [];
    return Array.from({ length: n }, (_, r) => v.slice(r * d, (r + 1) * d));
  });
  protected readonly max = computed(() => maxAbs(this.values() ?? []));

  protected strength(value: number): number {
    return Math.round(tintStrength(value, this.max()) * 100);
  }
  protected headOf(column: number): number {
    return headOfColumn(column, this.headSize());
  }
  /** True for the first column of every head after the first: draws the separator. */
  protected startsHead(column: number): boolean {
    return column > 0 && column % this.headSize() === 0;
  }
  protected cellName(row: number, column: number, value: number): string {
    return `${this.tab().name}, character ${this.labels()[row]}, position ${row}, d${column}: ${value}`;
  }

  protected select(kind: QkvKind): void {
    this.kind.set(kind);
  }

  protected onTabKey(event: KeyboardEvent, index: number): void {
    const last = QKV_TABS.length - 1;
    let next: number;
    switch (event.key) {
      case 'ArrowRight': next = index === last ? 0 : index + 1; break;
      case 'ArrowLeft': next = index === 0 ? last : index - 1; break;
      case 'Home': next = 0; break;
      case 'End': next = last; break;
      default: return;
    }
    event.preventDefault();
    this.kind.set(QKV_TABS[next].kind);
    (event.currentTarget as HTMLElement).parentElement
      ?.querySelectorAll<HTMLElement>('[role="tab"]')
      [next]?.focus();
  }

  protected selectRow(row: number): void {
    this.store.selectPosition(row);
  }

  protected readonly tolerance = CHECK_TOLERANCE;
  protected readonly fullPrecision = signal(false);

  /** The number being explained. Cleared for good when its position no longer exists. */
  protected readonly selected = linkedSignal<number, CellPosition | null>({
    source: () => this.rows().length,
    computation: (count, previous) => {
      const cell = previous?.value ?? null;
      return cell && cell.row < count ? cell : null;
    },
  });
  /** The one cell in the tab order; arrow keys move it. */
  private readonly focused = signal<CellPosition>({ row: 0, col: 0 });
  private readonly host = inject<ElementRef<HTMLElement>>(ElementRef);

  protected readonly explanation = computed(() => {
    const cell = this.selected();
    const forward = this.store.forward();
    if (!cell || !forward) return null;
    const weights = this.store.weights()?.tensors ?? [];
    return explainQkv(forward.trace, weights, this.kind(), this.dModel(), cell.row, cell.col);
  });

  protected readonly formula = computed(() => {
    const cell = this.selected();
    if (!cell) return '';
    const { short, kind } = this.tab();
    const col = String.raw`\textcolor{orange}{${cell.col}}`;
    return String.raw`${short}[~${cell.row}~][~${col}~] = \sum_{i=0}^{${this.dModel() - 1}} Z[~${cell.row}~][~i~] \times \mathrm{W${kind}}[~i~][~${col}~]`;
  });

  protected f(value: number): string {
    return this.fullPrecision() ? String(value).replace('-', '−') : fmt(value);
  }

  protected isSelected(row: number, col: number): boolean {
    const cell = this.selected();
    return cell?.row === row && cell.col === col;
  }

  protected tabStop(row: number, col: number): number {
    const cell = this.focused();
    const stopRow = Math.min(cell.row, this.rows().length - 1);
    return stopRow === row && cell.col === col ? 0 : -1;
  }

  protected selectCell(row: number, col: number): void {
    this.focused.set({ row, col });
    // A second click on the open cell closes its calculation.
    if (this.isSelected(row, col)) {
      this.selected.set(null);
      return;
    }
    this.selected.set({ row, col });
    this.selectRow(row);
  }

  /** Enter and Space activate the button natively; only movement is handled here. */
  protected onCellKey(event: KeyboardEvent, row: number, col: number): void {
    const lastRow = this.rows().length - 1;
    const lastCol = this.dModel() - 1;
    const moves: Record<string, CellPosition> = {
      ArrowUp: { row: Math.max(0, row - 1), col },
      ArrowDown: { row: Math.min(lastRow, row + 1), col },
      ArrowLeft: { row, col: Math.max(0, col - 1) },
      ArrowRight: { row, col: Math.min(lastCol, col + 1) },
      Home: { row, col: 0 },
      End: { row, col: lastCol },
    };
    const next = moves[event.key];
    if (!next) return;
    event.preventDefault();
    this.focused.set(next);
    this.host.nativeElement
      .querySelector<HTMLElement>(`button[data-cell="${next.row}-${next.col}"]`)
      ?.focus();
  }
}
