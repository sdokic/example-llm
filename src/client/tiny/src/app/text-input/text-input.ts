import { ChangeDetectionStrategy, Component, computed, inject } from '@angular/core';
import { ModelStore } from '../state/model.store';
import { tokenLabel } from '../tensor-view';

@Component({
  selector: 'app-text-input',
  templateUrl: './text-input.html',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class TextInput {
  protected readonly store = inject(ModelStore);

  protected readonly maxLength = computed(() => this.store.model()?.config.contextLength ?? 16);
  protected readonly allowed = computed(() =>
    (this.store.model()?.vocabulary ?? []).map(tokenLabel).join(' '),
  );

  protected onInput(event: Event): void {
    void this.store.setText((event.target as HTMLInputElement).value);
  }
}
