import { ChangeDetectionStrategy, Component, OnInit, inject } from '@angular/core';
import { ModelStore } from '../state/model.store';
import { DataTable } from './data-table';
import { LossChart } from './loss-chart';
import { LrChart } from './lr-chart';
import { RunSummary } from './run-summary';
import { SettingsTable } from './settings-table';
import { TrainingStore } from './training.store';

/** The Training screen: how the stories model was trained and how it ended up. Read-only. */
@Component({
  selector: 'app-training',
  changeDetection: ChangeDetectionStrategy.OnPush,
  imports: [RunSummary, LossChart, LrChart, DataTable, SettingsTable],
  templateUrl: './training.html',
})
export class Training implements OnInit {
  protected readonly store = inject(TrainingStore);
  protected readonly models = inject(ModelStore);

  ngOnInit(): void {
    void this.store.load();
  }
}
