import { ChangeDetectionStrategy, Component, effect, inject } from '@angular/core';
import { ModelStore } from '../state/model.store';
import { WriteStore } from '../state/write.store';
import { StoryView } from './story-view';
import { Timeline } from './timeline';
import { WriteForm } from './write-form';

/** The Write screen: the form, then the story. All state lives in `WriteStore`. */
@Component({
  selector: 'app-write',
  changeDetection: ChangeDetectionStrategy.OnPush,
  imports: [WriteForm, StoryView, Timeline],
  template: `
    <h2 class="h4">Write</h2>
    <p class="text-body-secondary">
      Type the start of a story. The model continues it one token at a time. The same settings give the same story.
    </p>
    <app-write-form />
    <app-story-view />
    <app-timeline />
  `,
})
export class Write {
  private readonly models = inject(ModelStore);
  private readonly store = inject(WriteStore);

  constructor() {
    // Fill the form from the API defaults as soon as the limits are known.
    effect(() => {
      if (this.models.limits()) this.store.ensureDefaults();
    });
  }
}
