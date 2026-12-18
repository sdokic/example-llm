import { ChangeDetectionStrategy, Component, inject } from '@angular/core';
import { ModelStore } from '../state/model.store';
import { TextInput } from '../text-input/text-input';
import { tokenLabel } from '../tensor-view';

/** The prompt and the chosen token position, shared by Explore and Experiments. Selection lives in ModelStore. */
@Component({
  selector: 'app-context',
  imports: [TextInput],
  templateUrl: './context.html',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class Context {
  protected readonly store = inject(ModelStore);
  protected readonly label = tokenLabel;
}
