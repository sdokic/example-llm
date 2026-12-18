import { ChangeDetectionStrategy, Component, computed, inject, signal } from '@angular/core';
import { WriteStore } from '../state/write.store';
import { CopyCheckStore } from './copy-check.store';
import { segmentsFor } from './copy-segments';

/** What each finished state says to a sighted user. The screen-reader line is `WriteStore.announcement`. */
export function terminalMessage(
  state: string,
  reason: string | null,
  tokens: number,
  error: string | null,
): string | null {
  const count = `${tokens} token${tokens === 1 ? '' : 's'}`;
  switch (state) {
    case 'completed':
      return reason === 'endOfStory'
        ? `The model ended the story after ${count}.`
        : `The token limit was reached after ${count}. The story may be cut off.`;
    case 'stopped':
      return `Stopped by you after ${count}. The text written so far is kept.`;
    case 'failed':
      return `Writing failed: ${error ?? 'unknown error'}`;
    default:
      return null;
  }
}

@Component({
  selector: 'app-story-view',
  changeDetection: ChangeDetectionStrategy.OnPush,
  templateUrl: './story-view.html',
  styleUrl: './story-view.css',
})
export class StoryView {
  protected readonly store = inject(WriteStore);
  protected readonly copyCheck = inject(CopyCheckStore);

  /** The prompt and the story cut into plain and copied pieces, while the result still describes this text. */
  protected readonly promptSegments = computed(() => {
    const r = this.copyCheck.current();
    const prompt = this.store.runPrompt();
    return r && this.copyCheck.storyOffset() > 0 ? segmentsFor(prompt, r.copiedRanges, 0) : [{ text: prompt, copied: false }];
  });
  protected readonly storySegments = computed(() => {
    const r = this.copyCheck.current();
    const story = this.store.generated();
    return r ? segmentsFor(story, r.copiedRanges, this.copyCheck.storyOffset()) : [{ text: story, copied: false }];
  });
  protected readonly copiedCount = computed(() => this.copyCheck.current()?.copiedRanges.length ?? 0);

  protected readonly copyState = signal<'idle' | 'copied' | 'manual'>('idle');

  protected readonly message = computed(() =>
    terminalMessage(this.store.state(), this.store.finishReason(), this.store.tokens(), this.store.errorMessage()),
  );
  protected readonly finished = computed(() => ['completed', 'stopped', 'failed'].includes(this.store.state()));
  protected readonly percent = computed(() => Math.round(this.store.progress() * 100));
  protected readonly fullText = computed(() => this.store.runPrompt() + this.store.generated());

  protected async copy(): Promise<void> {
    try {
      await navigator.clipboard.writeText(this.fullText());
      this.copyState.set('copied');
    } catch {
      this.copyState.set('manual');
    }
  }
}
