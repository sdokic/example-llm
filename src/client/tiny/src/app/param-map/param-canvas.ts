import {
  ChangeDetectionStrategy,
  Component,
  ElementRef,
  OnDestroy,
  afterNextRender,
  effect,
  inject,
  input,
  output,
  signal,
  untracked,
  viewChild,
} from '@angular/core';
import { intensity, maxAbs } from '../color';
import { ThemeService } from '../theme/theme.service';
import {
  CELL,
  CellRef,
  Layout,
  MapTensor,
  cellForIndex,
  cellRect,
  hitTest,
  layoutBlocks,
  moveFocus,
} from './layout';
import { exactValue } from './lookup';

function rgbVar(style: CSSStyleDeclaration, name: string): string {
  return style.getPropertyValue(name).trim().split(/\s+/).join(',');
}

/** Draws one cell per parameter on a canvas. Presentational: values and names come from inputs. */
@Component({
  selector: 'app-param-canvas',
  templateUrl: './param-canvas.html',
  styleUrl: './param-canvas.css',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class ParamCanvas implements OnDestroy {
  readonly values = input.required<Float32Array>();
  readonly tensors = input.required<readonly MapTensor[]>();
  readonly highlight = input<ReadonlySet<string>>(new Set());
  /** `change`: values are differences (later minus earlier) and `reference` holds the earlier values (case 020). */
  readonly mode = input<'values' | 'change' | 'gradient'>('values');
  readonly reference = input<Float32Array | null>(null);
  /** Change mode only: the magnitude that gets full color. One number, a number per tensor name, or null for the largest change. */
  readonly scale = input<number | ReadonlyMap<string, number> | null>(null);
  /** Flat indices of weights that an experiment edits. Drawn with a dashed outline. */
  readonly modified = input<ReadonlySet<number>>(new Set());

  /** False for an inspection-only map (the training copy): keys and clicks never select. */
  readonly selectable = input(true);
  /** The committed parameter: drawn with its own persistent outline. */
  readonly selected = input<{ tensor: string; index: number } | null>(null);
  /** Ask for this parameter to be the keyboard-inspected one (set from outside, never moves DOM focus). */
  readonly inspect = input<{ tensor: string; index: number } | null>(null);

  /** A click or Enter/Space on a cell: the tensor name and the index inside that tensor. */
  readonly cellSelect = output<{ tensor: string; index: number }>();

  private readonly canvas = viewChild.required<ElementRef<HTMLCanvasElement>>('canvas');
  private readonly theme = inject(ThemeService);
  private readonly width = signal(320);
  private observer?: ResizeObserver;

  private static nextId = 0;
  protected readonly helpId = `param-canvas-help-${ParamCanvas.nextId}`;
  protected readonly statusId = `param-canvas-status-${ParamCanvas.nextId++}`;
  protected readonly hovered = signal<number | null>(null);
  protected readonly focused = signal(0);
  /** Polite announcement text. Only user-driven moves and selections write it, never a value refresh. */
  protected readonly announcement = signal('');

  protected get layout(): Layout {
    return layoutBlocks(this.tensors(), this.width());
  }

  protected describeAt(index: number): string {
    const cell = cellForIndex(this.layout.blocks, index);
    const value = this.values()[index];
    if (!cell || value === undefined) return '';
    const local = index - cell.block.offset;
    const where = `${cell.block.name}, index ${local}, row ${cell.row}, column ${cell.col}`;
    if (this.mode() === 'change') {
      const ref = this.reference();
      const sign = value > 0 ? '+' : '';
      const sources =
        ref && ref[index] !== undefined
          ? ` (earlier ${exactValue(ref[index])}, later ${exactValue(Math.fround(ref[index] + value))})`
          : '';
      return `${where}, change ${sign}${exactValue(value)}${sources}`;
    }
    if (this.mode() === 'gradient') {
      const sign = value > 0 ? '+' : '';
      return `${where}, gradient ${sign}${exactValue(value)} (${value > 0 ? 'positive' : value < 0 ? 'negative' : 'zero'})`;
    }
    return `${where}, value ${exactValue(value)}`;
  }

  /** The keyboard-focused cell. Hover never replaces it. */
  protected description(): string {
    return this.describeAt(this.focused());
  }

  /** The cell under the pointer, shown separately. */
  protected hoverDescription(): string {
    const h = this.hovered();
    return h === null ? '' : this.describeAt(h);
  }

  protected selectedIndex(): number | null {
    const target = this.selected();
    if (!target) return null;
    const block = this.layout.blocks.find((b) => b.name === target.tensor);
    if (!block || !Number.isInteger(target.index) || target.index < 0 || target.index >= block.rows * block.cols) {
      return null;
    }
    return block.offset + target.index;
  }

  constructor() {
    afterNextRender(() => {
      const host = this.canvas().nativeElement.parentElement as HTMLElement;
      this.width.set(Math.max(200, Math.floor(host.clientWidth)));
      this.observer = new ResizeObserver(() => this.width.set(Math.max(200, Math.floor(host.clientWidth))));
      this.observer.observe(host);
    });
    effect(() => {
      this.theme.theme(); // redraw when the theme changes
      this.draw();
    });
    // Keep the inspected cell valid when data is replaced or resized.
    effect(() => {
      const total = this.values().length;
      untracked(() => {
        const f = this.focused();
        if (total === 0) this.focused.set(0);
        else if (f > total - 1) this.focused.set(total - 1);
        else if (f < 0) this.focused.set(0);
      });
    });
    // An outside selection moves the inspected cell without taking DOM focus.
    effect(() => {
      const target = this.inspect();
      if (!target) return;
      untracked(() => {
        const block = this.layout.blocks.find((b) => b.name === target.tensor);
        if (block && Number.isInteger(target.index) && target.index >= 0 && target.index < block.rows * block.cols) {
          this.focused.set(block.offset + target.index);
        }
      });
    });
  }

  ngOnDestroy(): void {
    this.observer?.disconnect();
  }

  protected onMove(event: MouseEvent): void {
    const cell = this.cellAt(event);
    this.hovered.set(cell ? cell.index : null);
  }

  protected onLeave(): void {
    this.hovered.set(null);
  }

  protected onClick(event: MouseEvent): void {
    const cell = this.cellAt(event);
    if (cell) {
      this.focused.set(cell.index);
      this.activate(cell.index);
    }
  }

  /** The one validated activation path for click and Enter/Space. */
  private activate(index: number): void {
    if (!this.selectable()) return;
    const cell = cellForIndex(this.layout.blocks, index);
    if (!cell || this.values()[index] === undefined) return;
    const local = index - cell.block.offset;
    this.cellSelect.emit({ tensor: cell.block.name, index: local });
    this.announcement.set(`Selected ${this.describeAt(index)}`);
  }

  protected onKey(event: KeyboardEvent): void {
    if (event.altKey || event.ctrlKey || event.metaKey) return;
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault(); // Space must not scroll the page
      if (event.repeat) return; // holding the key selects once
      if (this.values().length > 0) this.activate(this.focused());
      return;
    }
    const total = this.values().length;
    if (event.key.startsWith('Arrow') || event.key === 'Home' || event.key === 'End') {
      event.preventDefault();
      if (total === 0) return;
      const next = moveFocus(this.layout.blocks, this.focused(), event.key, total);
      this.focused.set(next);
      this.announcement.set(this.describeAt(next));
    }
  }

  private cellAt(event: MouseEvent): CellRef | null {
    const rect = this.canvas().nativeElement.getBoundingClientRect();
    return hitTest(this.layout.blocks, event.clientX - rect.left, event.clientY - rect.top);
  }

  private draw(): void {
    const el = this.canvas().nativeElement;
    const { blocks, height } = this.layout;
    const values = this.values();
    const highlight = this.highlight();
    const hovered = this.hovered();
    const focused = this.focused();
    const selectedIndex = this.selectedIndex();
    const dpr = globalThis.devicePixelRatio || 1;
    const w = this.width();
    el.width = Math.floor(w * dpr);
    el.height = Math.floor(height * dpr);
    el.style.width = `${w}px`;
    el.style.height = `${height}px`;
    const ctx = el.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, height);

    const style = getComputedStyle(el);
    // In forced-colors mode the page's custom colors are replaced, but canvas pixels are not. Use the system text
    // color (`color` resolves to CanvasText) for everything. Sign is then not told apart by color; the numeric
    // "Parameter values" table is the documented path for exact values (case 021).
    const forced = globalThis.matchMedia?.('(forced-colors: active)').matches ?? false;
    const system = style.color;
    const neg = forced ? '0 0 0' : rgbVar(style, '--llm-neg');
    const pos = forced ? '0 0 0' : rgbVar(style, '--llm-pos');
    const empty = forced ? 'transparent' : style.getPropertyValue('--bs-secondary-bg').trim() || '#ccc';
    const text = forced ? system : style.getPropertyValue('--bs-body-color').trim() || '#000';
    const accent = forced ? system : style.getPropertyValue('--bs-primary').trim() || '#06f';
    const largest = maxAbs(values);
    const scale = this.mode() === 'change' ? this.scale() : null;
    const anyHighlight = highlight.size > 0;

    ctx.font = '10px system-ui, sans-serif';
    ctx.textBaseline = 'top';
    for (const b of blocks) {
      const on = !anyHighlight || highlight.has(b.name);
      ctx.globalAlpha = on ? 1 : 0.3;
      ctx.fillStyle = text;
      ctx.fillText(b.name, b.x, b.y);
      const max = typeof scale === 'number' ? scale : scale instanceof Map ? (scale.get(b.name) ?? 0) : largest;
      for (let r = 0; r < b.rows; r++) {
        for (let c = 0; c < b.cols; c++) {
          const v = values[b.offset + r * b.cols + c];
          const { x, y } = cellRect(b, r, c);
          ctx.fillStyle = empty;
          ctx.fillRect(x, y, CELL, CELL);
          // A zero change is drawn as an empty cell in change mode so that "no change" is not a faint color.
          const none = this.mode() !== 'values' && v === 0;
          ctx.fillStyle = none ? 'transparent' : `rgba(${v < 0 ? neg : pos},${0.15 + 0.85 * intensity(v, max)})`;
          if (forced) {
            ctx.strokeStyle = text;
            ctx.lineWidth = 1;
            ctx.strokeRect(x, y, CELL, CELL);
          }
          ctx.fillRect(x, y, CELL, CELL);
        }
      }
      if (anyHighlight && on) {
        ctx.strokeStyle = accent;
        ctx.lineWidth = 1.5;
        ctx.strokeRect(b.x - 2, b.gridY - 2, b.cols * (CELL + 2) + 2, b.rows * (CELL + 2) + 2);
      }
    }
    ctx.globalAlpha = 1;
    ctx.setLineDash([3, 2]);
    ctx.strokeStyle = accent;
    ctx.lineWidth = 2;
    for (const index of this.modified()) {
      const cell = cellForIndex(blocks, index);
      if (!cell) continue;
      const { x, y } = cellRect(cell.block, cell.row, cell.col);
      ctx.strokeRect(x - 1, y - 1, CELL + 2, CELL + 2);
    }
    ctx.setLineDash([]);
    if (selectedIndex !== null) {
      const cell = cellForIndex(blocks, selectedIndex);
      if (cell) {
        const { x, y } = cellRect(cell.block, cell.row, cell.col);
        ctx.strokeStyle = accent;
        ctx.lineWidth = 3;
        ctx.strokeRect(x - 2, y - 2, CELL + 4, CELL + 4);
      }
    }
    for (const index of new Set([hovered, values.length > 0 ? focused : null])) {
      const cell = index === null ? null : cellForIndex(blocks, index);
      if (!cell) continue;
      const { x, y } = cellRect(cell.block, cell.row, cell.col);
      ctx.strokeStyle = text;
      ctx.lineWidth = 2;
      ctx.strokeRect(x - 1, y - 1, CELL + 2, CELL + 2);
    }
  }
}
