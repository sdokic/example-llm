import { ChangeDetectionStrategy, Component, computed, inject } from '@angular/core';
import { describeLoss } from './chart-description';
import { LOSS_FRAME, nearestIndex, niceMax, points, ticks, xOf, yOf } from './chart-layout';
import { TrainingStore } from './training.store';

/**
 * Training and validation loss against the step, with a labelled line for the loss of a random guess. SVG drawn here:
 * a row maps to a position by layout only, every number comes from the rows. The container scrolls on a narrow screen
 * and takes the arrow keys to move the selected point.
 */
@Component({
  selector: 'app-loss-chart',
  changeDetection: ChangeDetectionStrategy.OnPush,
  styleUrl: './chart.css',
  template: `
    @if (run(); as r) {
      <div
        class="chart-scroll"
        tabindex="0"
        role="group"
        aria-label="Loss chart. Use the left and right arrow keys to move between reports."
        aria-describedby="loss-description"
        data-testid="loss-chart"
        (keydown)="key($event)"
      >
        <svg
          class="chart"
          [attr.viewBox]="'0 0 ' + frame.width + ' ' + frame.height"
          role="img"
          aria-labelledby="loss-title"
          (click)="click($event)"
        >
          <title id="loss-title">Training and validation loss against the training step</title>
          <!-- grid and axes -->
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
          <text class="axis-label" x="12" [attr.y]="(frame.top + frame.height - frame.bottom) / 2" text-anchor="middle" [attr.transform]="'rotate(-90 12 ' + (frame.top + frame.height - frame.bottom) / 2 + ')'">loss</text>

          <!-- the loss of a random guess -->
          <line class="series-random" [attr.x1]="frame.left" [attr.x2]="frame.width - frame.right" [attr.y1]="y(r.uniformLoss)" [attr.y2]="y(r.uniformLoss)" data-testid="random-line" />
          <text class="line-label" [attr.x]="frame.width - frame.right - 4" [attr.y]="y(r.uniformLoss) - 5" text-anchor="end" data-testid="random-label">
            random guess: ln({{ r.config.vocab.toLocaleString('en-US') }}) = {{ r.uniformLoss.toFixed(2) }}
          </text>

          <!-- the series -->
          <polyline class="series-train" [attr.points]="trainPoints()" fill="none" data-testid="train-line" />
          <polyline class="series-validation" [attr.points]="validationPoints()" fill="none" data-testid="validation-line" />
          @for (p of validationMarkers(); track p.step) {
            <rect class="marker" [attr.x]="p.x - 3.5" [attr.y]="p.y - 3.5" width="7" height="7" data-testid="validation-marker" />
          }

          <!-- the selected report -->
          @if (selectedX(); as sx) {
            <line class="selection" [attr.x1]="sx" [attr.x2]="sx" [attr.y1]="frame.top" [attr.y2]="frame.height - frame.bottom" data-testid="selection-line" />
          }
        </svg>
      </div>

      <ul class="legend list-inline small" aria-label="Legend">
        <li class="list-inline-item">
          <svg width="34" height="10" aria-hidden="true"><line x1="0" x2="34" y1="5" y2="5" class="series-train" /></svg>
          training loss (solid line)
        </li>
        <li class="list-inline-item">
          <svg width="34" height="10" aria-hidden="true"><line x1="0" x2="34" y1="5" y2="5" class="series-validation" /><rect class="marker" x="13" y="1.5" width="7" height="7" /></svg>
          validation loss (dashed line, square markers)
        </li>
        <li class="list-inline-item">
          <svg width="34" height="10" aria-hidden="true"><line x1="0" x2="34" y1="5" y2="5" class="series-random" /></svg>
          loss of a random guess (dotted line)
        </li>
      </ul>

      <p id="loss-description" class="small mb-2" data-testid="loss-description">{{ description() }}</p>
    }
  `,
})
export class LossChart {
  private readonly store = inject(TrainingStore);
  protected readonly frame = LOSS_FRAME;
  protected readonly run = this.store.run;

  private readonly maxStep = computed(() => this.store.rows().at(-1)?.step ?? 1);
  private readonly maxLoss = computed(() => {
    const r = this.run();
    if (!r) return 1;
    return niceMax(Math.max(r.uniformLoss, ...r.rows.map((row) => row.trainLoss)), 4);
  });

  protected readonly yTicks = computed(() => ticks(this.maxLoss(), 4));
  protected readonly xTicks = computed(() => ticks(this.maxStep(), 5));
  protected readonly description = computed(() => describeLoss(this.store.rows(), this.run()?.uniformLoss ?? 0));

  protected x(step: number): number {
    return xOf(this.frame, step, this.maxStep());
  }

  protected y(value: number): number {
    return yOf(this.frame, value, this.maxLoss());
  }

  protected readonly trainPoints = computed(() => points(this.store.rows().map((r) => [this.x(r.step), this.y(r.trainLoss)] as const)));

  private readonly validationRows = computed(() => this.store.rows().filter((r) => r.validationLoss !== null));
  protected readonly validationPoints = computed(() =>
    points(this.validationRows().map((r) => [this.x(r.step), this.y(r.validationLoss as number)] as const)),
  );
  protected readonly validationMarkers = computed(() =>
    this.validationRows().map((r) => ({ step: r.step, x: this.x(r.step), y: this.y(r.validationLoss as number) })),
  );

  protected readonly selectedX = computed(() => {
    const row = this.store.selectedRow();
    return row ? this.x(row.step) : null;
  });

  protected click(event: MouseEvent): void {
    const svg = event.currentTarget as SVGSVGElement;
    const box = svg.getBoundingClientRect();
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
