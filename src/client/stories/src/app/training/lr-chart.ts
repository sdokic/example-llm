import { ChangeDetectionStrategy, Component, computed, inject } from '@angular/core';
import { describeSchedule } from './chart-description';
import { LR_FRAME, nearestIndex, niceMax, points, ticks, xOf, yOf } from './chart-layout';
import { TrainingStore } from './training.store';

/** The learning rate against the step, from the logged rows (not recomputed), with the warm-up end and the peak marked. */
@Component({
  selector: 'app-lr-chart',
  changeDetection: ChangeDetectionStrategy.OnPush,
  styleUrl: './chart.css',
  template: `
    @if (run(); as r) {
      <div
        class="chart-scroll"
        tabindex="0"
        role="group"
        aria-label="Learning rate chart. Use the left and right arrow keys to move between reports."
        aria-describedby="lr-description"
        data-testid="lr-chart"
        (keydown)="key($event)"
      >
        <svg class="chart" [attr.viewBox]="'0 0 ' + frame.width + ' ' + frame.height" role="img" aria-labelledby="lr-title" (click)="click($event)">
          <title id="lr-title">Learning rate against the training step</title>
          @for (t of yTicks(); track t) {
            <line class="grid" [attr.x1]="frame.left" [attr.x2]="frame.width - frame.right" [attr.y1]="y(t)" [attr.y2]="y(t)" />
            <text class="tick" [attr.x]="frame.left - 6" [attr.y]="y(t) + 4" text-anchor="end">{{ t }}</text>
          }
          @for (t of xTicks(); track t) {
            <text class="tick" [attr.x]="x(t)" [attr.y]="frame.height - frame.bottom + 16" text-anchor="middle">{{ t.toLocaleString('en-US') }}</text>
          }
          <line class="axis" [attr.x1]="frame.left" [attr.x2]="frame.left" [attr.y1]="frame.top" [attr.y2]="frame.height - frame.bottom" />
          <line class="axis" [attr.x1]="frame.left" [attr.x2]="frame.width - frame.right" [attr.y1]="frame.height - frame.bottom" [attr.y2]="frame.height - frame.bottom" />
          <text class="axis-label" [attr.x]="(frame.left + frame.width - frame.right) / 2" [attr.y]="frame.height - 6" text-anchor="middle">training step</text>

          <line class="series-warmup" [attr.x1]="x(r.options.warmupSteps)" [attr.x2]="x(r.options.warmupSteps)" [attr.y1]="frame.top" [attr.y2]="frame.height - frame.bottom" data-testid="warmup-line" />
          <text class="line-label" [attr.x]="x(r.options.warmupSteps) + 4" [attr.y]="frame.top + 12" data-testid="warmup-label">warm-up ends at step {{ r.options.warmupSteps.toLocaleString('en-US') }}</text>

          <polyline class="series-train" [attr.points]="linePoints()" fill="none" data-testid="lr-line" />

          @if (peak(); as p) {
            <circle class="peak" [attr.cx]="x(p.step)" [attr.cy]="y(p.learningRate)" r="5" data-testid="peak-marker" />
            <text class="line-label" [attr.x]="x(p.step) + 8" [attr.y]="y(p.learningRate) - 6" data-testid="peak-label">peak {{ p.learningRate.toPrecision(3) }} at step {{ p.step.toLocaleString('en-US') }}</text>
          }
          @if (selectedX(); as sx) {
            <line class="selection" [attr.x1]="sx" [attr.x2]="sx" [attr.y1]="frame.top" [attr.y2]="frame.height - frame.bottom" />
          }
        </svg>
      </div>
      <p id="lr-description" class="small mb-2" data-testid="lr-description">{{ description() }}</p>
    }
  `,
})
export class LrChart {
  private readonly store = inject(TrainingStore);
  protected readonly frame = LR_FRAME;
  protected readonly run = this.store.run;

  private readonly maxStep = computed(() => this.store.rows().at(-1)?.step ?? 1);
  private readonly maxRate = computed(() => niceMax(Math.max(...this.store.rows().map((r) => r.learningRate), 1e-9), 4));

  protected readonly yTicks = computed(() => ticks(this.maxRate(), 4));
  protected readonly xTicks = computed(() => ticks(this.maxStep(), 5));
  protected readonly description = computed(() => describeSchedule(this.store.rows(), this.run()?.options.warmupSteps ?? 0));

  /** The logged row with the highest learning rate, read from the rows. */
  protected readonly peak = computed(() => {
    const rows = this.store.rows();
    if (rows.length === 0) return null;
    return rows.reduce((best, r) => (r.learningRate > best.learningRate ? r : best), rows[0]);
  });

  protected readonly linePoints = computed(() => points(this.store.rows().map((r) => [this.x(r.step), this.y(r.learningRate)] as const)));

  protected readonly selectedX = computed(() => {
    const row = this.store.selectedRow();
    return row ? this.x(row.step) : null;
  });

  protected x(step: number): number {
    return xOf(this.frame, step, this.maxStep());
  }

  protected y(value: number): number {
    return yOf(this.frame, value, this.maxRate());
  }

  protected click(event: MouseEvent): void {
    const box = (event.currentTarget as SVGSVGElement).getBoundingClientRect();
    if (box.width === 0) return;
    const x = ((event.clientX - box.left) / box.width) * this.frame.width;
    this.store.select(nearestIndex(this.store.rows().map((r) => this.x(r.step)), x));
  }

  protected key(event: KeyboardEvent): void {
    const moves: Record<string, () => void> = {
      ArrowLeft: () => this.store.move(-1),
      ArrowRight: () => this.store.move(1),
      Home: () => this.store.select(0),
      End: () => this.store.select(this.store.rows().length - 1),
    };
    const move = moves[event.key];
    if (move) {
      event.preventDefault();
      move();
    }
  }
}
