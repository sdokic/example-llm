import {
  ChangeDetectionStrategy,
  Component,
  ElementRef,
  computed,
  effect,
  inject,
  input,
  output,
  viewChild,
} from '@angular/core';
import { ThemeService } from '../shell/theme.service';
import { CellRef, DrawContext, cellAt, drawHeatmap } from './heatmap';

/**
 * One causal heatmap on a canvas. The picture is drawn once per matrix and theme by a pure function; the selected row
 * and the focused cell are plain elements laid over it, so selecting never redraws the 128 x 128 cells.
 */
@Component({
  selector: 'app-head-canvas',
  changeDetection: ChangeDetectionStrategy.OnPush,
  styleUrl: './head-canvas.css',
  template: `
    <div class="wrap" [style.width.px]="size()" [style.height.px]="size()">
      <canvas
        #canvas
        [attr.width]="size()"
        [attr.height]="size()"
        [attr.aria-label]="label()"
        role="img"
        (click)="pick($event, 'click')"
        (pointermove)="pick($event, 'hover')"
      ></canvas>
      @if (selectedRow() !== null) {
        <div class="row-outline" [style.top.px]="(selectedRow() ?? 0) * cell()" [style.height.px]="cell()" [style.width.px]="size()" data-testid="row-outline"></div>
      }
      @if (focusCell(); as f) {
        <div class="focus-cell" [style.left.px]="f.col * cell()" [style.top.px]="f.row * cell()" [style.width.px]="cell()" [style.height.px]="cell()" data-testid="focus-cell"></div>
      }
    </div>
  `,
})
export class HeadCanvas {
  private readonly theme = inject(ThemeService);
  private readonly canvas = viewChild.required<ElementRef<HTMLCanvasElement>>('canvas');

  readonly matrix = input.required<number[][]>();
  readonly cell = input.required<number>();
  readonly label = input('Attention heatmap');
  readonly selectedRow = input<number | null>(null);
  readonly focusCell = input<CellRef | null>(null);

  /** A click on a cell (row and column), or null when it was above the diagonal. */
  readonly cellClicked = output<CellRef | null>();
  readonly cellHovered = output<CellRef | null>();

  protected readonly size = computed(() => this.matrix().length * this.cell());

  constructor() {
    effect(() => {
      const matrix = this.matrix();
      const cell = this.cell();
      const theme = this.theme.theme();
      const canvas = this.canvas().nativeElement;
      // Setting the size above clears the canvas; draw after it.
      queueMicrotask(() => {
        const ctx = canvas.getContext('2d');
        if (ctx && matrix.length > 0) drawHeatmap(ctx as unknown as DrawContext, matrix, cell, theme);
      });
    });
  }

  protected pick(event: MouseEvent, kind: 'click' | 'hover'): void {
    const box = this.canvas().nativeElement.getBoundingClientRect();
    const hit = cellAt(event.clientX - box.left, event.clientY - box.top, this.cell(), this.matrix().length);
    if (kind === 'click') this.cellClicked.emit(hit);
    else this.cellHovered.emit(hit);
  }
}
