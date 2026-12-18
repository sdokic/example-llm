import { ChangeDetectionStrategy, Component, computed, effect, input, output, signal, untracked } from '@angular/core';
import { MapTensor } from './layout';
import {
  PAGE_SIZE,
  countOf,
  exactValue,
  filterNames,
  pageCount,
  pageOf,
  pageRange,
  parseLocalIndex,
  rowCol,
} from './lookup';

export interface ParamTarget {
  readonly tensor: string;
  readonly index: number;
}

/** Searchable numeric alternative to the parameter map: filter tensors, look up an index, page through values. */
@Component({
  selector: 'app-param-values',
  templateUrl: './param-values.html',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class ParamValues {
  readonly values = input.required<Float32Array>();
  readonly tensors = input.required<readonly MapTensor[]>();
  /** The committed parameter, or null. */
  readonly selected = input<ParamTarget | null>(null);
  /** Shows the Select action. Off for inspection-only data. */
  readonly selectable = input(true);
  /** What the numbers are, for the column heading. */
  readonly valueLabel = input('Value');
  readonly select = output<ParamTarget>();

  protected readonly pageSize = PAGE_SIZE;
  protected readonly filter = signal('');
  protected readonly tensorName = signal('');
  protected readonly page = signal(0);
  protected readonly lookup = signal('');
  protected readonly lookupError = signal<string | null>(null);
  protected readonly notice = signal<string | null>(null);

  protected readonly visibleNames = computed(() =>
    filterNames(
      this.tensors().map((t) => t.name),
      this.filter(),
    ),
  );

  /** The tensor being browsed: the chosen one if it is still listed, else the first listed. */
  protected readonly current = computed(() => {
    const names = this.visibleNames();
    const name = names.includes(this.tensorName()) ? this.tensorName() : (names[0] ?? '');
    return this.tensors().find((t) => t.name === name) ?? null;
  });

  protected readonly count = computed(() => {
    const t = this.current();
    return t ? countOf(t.shape) : 0;
  });
  protected readonly pages = computed(() => pageCount(this.count()));
  protected readonly range = computed(() => pageRange(this.count(), this.page()));

  protected readonly rows = computed(() => {
    const t = this.current();
    if (!t) return [];
    const { start, end } = this.range();
    const out: { index: number; row: number; col: number; value: string }[] = [];
    for (let i = start; i < end; i++) {
      const v = this.values()[t.offset + i];
      if (v === undefined) break;
      out.push({ index: i, ...rowCol(t.shape, i), value: exactValue(v) });
    }
    return out;
  });

  /** True when the committed parameter exists but is not in the rows shown. */
  protected readonly selectionHidden = computed(() => {
    const sel = this.selected();
    if (!sel) return false;
    const t = this.tensors().find((x) => x.name === sel.tensor);
    if (!t || sel.index < 0 || sel.index >= countOf(t.shape)) return false;
    if (this.current()?.name !== sel.tensor) return true;
    const { start, end } = this.range();
    return sel.index < start || sel.index >= end;
  });

  protected readonly selectionLabel = computed(() => {
    const sel = this.selected();
    return sel ? `${sel.tensor}[ ${sel.index} ]` : null;
  });

  constructor() {
    // A page must exist after the tensor or data changes.
    effect(() => {
      const last = this.pages() - 1;
      untracked(() => {
        if (this.page() > last) this.page.set(last);
      });
    });
  }

  protected setFilter(event: Event): void {
    this.filter.set((event.target as HTMLInputElement).value);
    this.page.set(0);
    this.notice.set(null);
  }

  protected chooseTensor(event: Event): void {
    this.tensorName.set((event.target as HTMLSelectElement).value);
    this.page.set(0);
    this.lookupError.set(null);
  }

  protected setLookup(event: Event): void {
    this.lookup.set((event.target as HTMLInputElement).value);
  }

  protected go(delta: number): void {
    this.page.update((p) => Math.min(this.pages() - 1, Math.max(0, p + delta)));
  }

  /** Direct lookup: a valid index selects that parameter and shows its page. Invalid input changes nothing. */
  protected submitLookup(event?: Event): void {
    event?.preventDefault();
    const t = this.current();
    if (!t) {
      this.lookupError.set('No tensor is listed. Clear the filter first.');
      return;
    }
    const result = parseLocalIndex(this.lookup(), this.count());
    if (!result.ok) {
      this.lookupError.set(result.message);
      return;
    }
    this.lookupError.set(null);
    this.page.set(pageOf(result.index));
    this.select.emit({ tensor: t.name, index: result.index });
  }

  protected choose(index: number): void {
    const t = this.current();
    if (t) this.select.emit({ tensor: t.name, index });
  }

  protected isSelected(index: number): boolean {
    const sel = this.selected();
    return !!sel && sel.tensor === this.current()?.name && sel.index === index;
  }

  /** Shows the committed parameter's tensor and page, clearing a filter that hides it. */
  reveal(target: ParamTarget | null = this.selected()): void {
    if (!target) return;
    const t = this.tensors().find((x) => x.name === target.tensor);
    if (!t || target.index < 0 || target.index >= countOf(t.shape)) return;
    if (!filterNames([t.name], this.filter()).length) {
      this.filter.set('');
      this.notice.set('The filter was cleared to show the selected parameter.');
    } else {
      this.notice.set(null);
    }
    this.tensorName.set(t.name);
    this.page.set(pageOf(target.index));
  }

  protected showSelected(): void {
    this.reveal();
  }
}
