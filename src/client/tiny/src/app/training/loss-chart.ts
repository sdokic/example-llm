import { ChangeDetectionStrategy, Component, computed, input } from '@angular/core';
import { CHART, chartGeometry, describeLoss } from './loss-math';
import { LossPoint } from './training.store';

/** Presentational loss curve. Training is a solid line with circles, validation a dashed line with squares. */
@Component({
  selector: 'app-loss-chart',
  templateUrl: './loss-chart.html',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class LossChart {
  readonly points = input.required<readonly LossPoint[]>();
  /** Loss of a uniform guess, drawn as a reference line. */
  readonly reference = input<number | null>(null);
  readonly totalSteps = input(0);

  protected readonly chart = CHART;
  protected readonly geometry = computed(() => chartGeometry(this.points(), this.reference(), this.totalSteps()));
  protected readonly last = computed(() => this.points().at(-1) ?? null);
  protected readonly lastTraining = computed(() => this.geometry().trainingPoints.at(-1) ?? null);
  protected readonly lastValidation = computed(() => this.geometry().validationPoints.at(-1) ?? null);

  protected readonly summary = computed(() => describeLoss(this.points(), this.reference()));

  protected format(value: number): string {
    return value.toFixed(4);
  }
}
