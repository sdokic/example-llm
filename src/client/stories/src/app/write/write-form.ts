import { ChangeDetectionStrategy, Component, computed, inject } from '@angular/core';
import { NumberLimit } from '../api/models';
import { ModelStore } from '../state/model.store';
import { WriteFields } from '../state/write-form';
import { WriteStore } from '../state/write.store';
import { EXAMPLE_PROMPTS } from './example-prompts';

const fmt = (n: number) => n.toLocaleString('en-US');

function range(l: NumberLimit): string {
  const low = l.minExclusive ? `above ${fmt(l.min)}` : `from ${fmt(l.min)}`;
  return `${low} to ${fmt(l.max)}${l.default === null ? '' : `, default ${fmt(l.default)}`}`;
}

@Component({
  selector: 'app-write-form',
  changeDetection: ChangeDetectionStrategy.OnPush,
  templateUrl: './write-form.html',
})
export class WriteForm {
  protected readonly store = inject(WriteStore);
  protected readonly models = inject(ModelStore);
  protected readonly examples = EXAMPLE_PROMPTS;

  /** Fields are disabled, not hidden, when the API is unavailable and while a story is being written. */
  protected readonly locked = computed(() => !this.models.ready() || this.store.busy());

  protected readonly hints = computed(() => {
    const l = this.models.limits();
    if (!l) return null;
    return {
      temperature: range(l.temperature),
      topK: `${range(l.topK)}; 0 means no limit`,
      seed: `${range(l.seed)}`,
      maxTokens: range(l.maxTokens),
    };
  });

  protected readonly promptLimit = computed(() => this.models.limits()?.maxPromptChars ?? null);

  protected readonly topKNoLimit = computed(() => this.store.fields().topK.trim() === '0');

  protected set(name: keyof WriteFields, event: Event): void {
    this.store.setField(name, (event.target as HTMLInputElement | HTMLTextAreaElement).value);
  }

  protected useExample(prompt: string): void {
    this.store.setField('prompt', prompt);
  }

  protected submit(event: Event): void {
    event.preventDefault();
    void this.store.write();
  }
}
