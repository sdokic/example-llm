import { ChangeDetectionStrategy, Component, ElementRef, Injector, afterNextRender, computed, inject } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { InfoTip } from '../info-tip/info-tip';
import { ParamCanvas } from '../param-map/param-canvas';
import { LossChart } from './loss-chart';
import { SampleList } from './sample-list';
import { ModelStore } from '../state/model.store';
import { TrainingCompare } from './compare';
import { TrainingStore } from './training.store';
import { TrainingSummary } from './training-summary';

/** Section: train a new model from random weights on the server and watch the loss, the weights and the samples. */
@Component({
  selector: 'app-training',
  imports: [FormsModule, InfoTip, ParamCanvas, LossChart, SampleList, TrainingCompare, TrainingSummary],
  templateUrl: './training.html',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class Training {
  protected readonly store = inject(TrainingStore);
  protected readonly loadedFlat = inject(ModelStore).flat;
  private readonly host = inject<ElementRef<HTMLElement>>(ElementRef);
  private readonly injector = inject(Injector);

  /** Starts a run. If the settings are not valid, nothing starts and the first marked field gets focus. */
  protected start(): void {
    if (this.store.start()) return;
    afterNextRender(
      () => {
        const first = this.store.invalidFields()[0];
        if (first) this.host.nativeElement.querySelector<HTMLElement>(`#t-${first}`)?.focus();
      },
      { injector: this.injector },
    );
  }

  protected readonly percent = computed(() => {
    const total = this.store.totalSteps();
    return total > 0 ? Math.min(100, Math.round((this.store.step() / total) * 100)) : 0;
  });

  protected readonly statusText = computed(() => {
    switch (this.store.status()) {
      case 'connecting':
        return 'Connecting to the training service.';
      case 'waiting':
        return 'Connected. Waiting for the server to start training.';
      case 'training':
        return 'Training.';
      case 'completed':
        return 'Completed.';
      case 'stopped':
        return this.accepted()
          ? `Stopped at step ${this.store.step()} of ${this.store.totalSteps()}.`
          : 'Stopped before training started.';
      case 'failed':
        return 'Failed.';
      default:
        return '';
    }
  });

  /** True once the server has accepted the run (the started event arrived). */
  protected readonly accepted = computed(() => this.store.totalSteps() > 0);

  /** Training time as m:ss. Connecting and waiting are not training time. */
  protected readonly elapsedText = computed(() => {
    const seconds = Math.floor(this.store.elapsedMs() / 1000);
    return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`;
  });

  protected format(value: number): string {
    return value.toFixed(4);
  }
}
