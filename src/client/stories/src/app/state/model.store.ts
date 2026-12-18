import { Injectable, computed, inject, signal } from '@angular/core';
import { ApiUnavailableError, ApiUnreachableError, StoriesApi } from '../api/stories-api.service';
import { Problem, StoriesModel } from '../api/models';

export type Availability = 'loading' | 'unreachable' | 'unavailable' | 'ready';

/** Where the stories API is expected to run, shown when it cannot be reached. */
export const API_ADDRESS = 'http://localhost:5090';
export const START_API_COMMAND = 'dotnet run --project src/llm/stories/Llm.Stories.Api';

@Injectable({ providedIn: 'root' })
export class ModelStore {
  private readonly api = inject(StoriesApi);

  readonly availability = signal<Availability>('loading');
  readonly model = signal<StoriesModel | null>(null);
  readonly problems = signal<Problem[]>([]);
  readonly howToFix = signal<string[]>([]);
  readonly errorMessage = signal<string | null>(null);

  readonly ready = computed(() => this.availability() === 'ready');
  readonly limits = computed(() => this.model()?.capabilities.generation ?? null);

  readonly tokenizeLimits = computed(() => this.model()?.capabilities.tokenize ?? null);
  readonly vocabularyLimits = computed(() => this.model()?.capabilities.vocabulary ?? null);
  readonly copyCheckLimits = computed(() => this.model()?.capabilities.copyCheck ?? null);
  readonly vocabSize = computed(() => this.model()?.tokenizer.vocabSize ?? 0);

  /** One line for the header, for example "4 blocks, d_model 128, 1,331,968 parameters, 4,096-token vocabulary". */
  readonly summary = computed(() => {
    const m = this.model();
    if (!m) return null;
    const n = (v: number) => v.toLocaleString('en-US');
    return `${m.config.blocks} blocks, d_model ${m.config.dModel}, ${n(m.parameters.total)} parameters, ${n(m.tokenizer.vocabSize)}-token vocabulary`;
  });

  /** Checks the API again. Safe to call repeatedly (Retry). */
  async load(): Promise<void> {
    this.availability.set('loading');
    this.errorMessage.set(null);
    try {
      const status = await this.api.status();
      this.problems.set(status.problems);
      this.howToFix.set(status.howToFix);
      if (!status.available) {
        this.model.set(null);
        this.availability.set('unavailable');
        return;
      }
      this.model.set(await this.api.model());
      this.availability.set('ready');
    } catch (e) {
      this.model.set(null);
      if (e instanceof ApiUnreachableError) {
        this.availability.set('unreachable');
      } else if (e instanceof ApiUnavailableError) {
        this.availability.set('unavailable');
        this.errorMessage.set(e.message);
      } else {
        this.availability.set('unreachable');
        this.errorMessage.set(e instanceof Error ? e.message : 'Unknown error.');
      }
    }
  }
}
