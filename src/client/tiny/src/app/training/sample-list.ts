import { ChangeDetectionStrategy, Component, input } from '@angular/core';
import { SampleEntry } from './training.store';

/** The latest generated sample and the earlier ones, oldest first, so the change from random letters to sentences reads top to bottom. */
@Component({
  selector: 'app-sample-list',
  templateUrl: './sample-list.html',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class SampleList {
  readonly samples = input.required<readonly SampleEntry[]>();
}
