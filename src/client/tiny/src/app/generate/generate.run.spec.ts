import { ComponentFixture, TestBed } from '@angular/core/testing';
import { ApiService } from '../api/api.service';
import { GenerateEvent, GenerateRequest } from '../api/models';
import { GenerationStreamError } from '../api/generation-events';
import { ModelStore } from '../state/model.store';
import { StubApi } from '../testing/stub-api';
import { Generate } from './generate';

/** Case 014: run lifecycle, terminal states, races, copy and reuse. */
describe('Generate run lifecycle', () => {
  let fixture: ComponentFixture<Generate>;
  let api: StubApi;
  let el: HTMLElement;
  let store: ModelStore;

  beforeEach(async () => {
    api = new StubApi();
    await TestBed.configureTestingModule({
      imports: [Generate],
      providers: [{ provide: ApiService, useValue: api }],
    }).compileComponents();
    store = TestBed.inject(ModelStore);
    await store.load();
    // The tests below depend on this text, not on the app's default prompt.
    await store.setText('hello.', true);
    fixture = TestBed.createComponent(Generate);
    el = fixture.nativeElement;
    fixture.detectChanges();
  });

  const button = (text: string) =>
    Array.from(el.querySelectorAll('button')).find((b) => b.textContent?.trim() === text) as HTMLButtonElement;
  const q = (testid: string) => el.querySelector(`[data-testid="${testid}"]`) as HTMLElement | null;
  const status = () => q('status')?.textContent?.trim();
  const output = () => q('output')?.textContent?.replace(/\s+/g, ' ').trim();

  async function settle(): Promise<void> {
    await fixture.whenStable();
    await new Promise((r) => setTimeout(r));
    fixture.detectChanges();
  }

  async function generate(): Promise<void> {
    button('Generate').click();
    await settle();
  }

  /** A stream the test controls event by event. */
  function manualStream(): { push: (e: GenerateEvent) => void; end: () => void; fail: (e: unknown) => void } {
    const queue: GenerateEvent[] = [];
    let wake: (() => void) | null = null;
    let done = false;
    let failure: unknown = null;
    const notify = () => {
      wake?.();
      wake = null;
    };
    api.generate = async function* (request: GenerateRequest, signal?: AbortSignal) {
      api.generateRequests.push(request);
      for (;;) {
        if (signal?.aborted) throw new DOMException('Aborted', 'AbortError');
        if (queue.length > 0) {
          yield queue.shift() as GenerateEvent;
          continue;
        }
        if (failure) throw failure;
        if (done) return;
        await new Promise<void>((r) => (wake = r));
      }
    };
    return {
      push: (e) => {
        queue.push(e);
        notify();
      },
      end: () => {
        done = true;
        notify();
      },
      fail: (e) => {
        failure = e;
        notify();
      },
    };
  }

  const started: GenerateEvent = { type: 'started', streamVersion: 2, totalSteps: 16, contextLength: 4 };
  const step = (n: number, text: string, contextStart = 0): GenerateEvent => ({
    type: 'step',
    step: n,
    token: n,
    text,
    probabilities: [],
    contextStart,
  });

  it('groups the status, progress, exact output and terminal actions in a named result region', async () => {
    api.generateSteps = [' ', 'b'];
    await generate();
    const region = q('output-region')!;
    expect(region.getAttribute('aria-labelledby')).toBe('g-output-title');
    expect(region.querySelector('#g-output-title')!.textContent).toBe('Generated text');
    expect(region.contains(q('run'))).toBeTrue();
    expect(region.querySelector('[role="progressbar"]')).not.toBeNull();
    expect(region.contains(q('output'))).toBeTrue();
    expect(q('output')!.textContent!.trim()).toBe('hello. b');
    expect(q('output')!.querySelector('mark')!.textContent).toBe(' b');
    expect(region.contains(button('Copy full text'))).toBeTrue();
    expect(region.contains(button('Use as prompt'))).toBeTrue();
    expect(region.closest('form')).toBeNull();
    expect(button('Copy full text').type).toBe('button');
    expect(button('Use as prompt').type).toBe('button');
    expect(region.contains(q('context-explanation'))).toBeFalse();
    expect(region.contains(el.querySelector('app-generation-timeline'))).toBeFalse();
  });

  it('allows inspection of advanced settings during a run while inputs stay disabled and Cancel stays usable', async () => {
    const stream = manualStream();
    button('Generate').click();
    await settle();
    const advanced = q('advanced-settings') as HTMLDetailsElement;
    advanced.querySelector('summary')!.click();
    await settle();
    expect(advanced.open).toBeTrue();
    for (const input of el.querySelectorAll<HTMLInputElement>('input')) expect(input.disabled).toBeTrue();
    expect(button('Cancel').disabled).toBeFalse();
    expect(api.generateRequests[0]).toEqual({ prompt: 'hello.', temperature: 1, seed: 1, steps: 16 });
    button('Cancel').click();
    stream.end();
    await settle();
    expect(status()).toContain('Cancelled');
  });

  it('starts idle and shows Connecting, then Generating with a count, then Completed', async () => {
    expect(status()).toBeUndefined();
    const s = manualStream();
    button('Generate').click();
    await settle();
    expect(status()).toBe('Connecting…');
    expect(q('announcement')?.textContent).toContain('Connecting');

    s.push(started);
    await settle();
    expect(status()).toBe('Generating: 0 of 16');
    s.push(step(0, 'x'));
    s.push(step(1, 'y'));
    await settle();
    expect(status()).toBe('Generating: 2 of 16');
    const bar = el.querySelector('[role="progressbar"]') as HTMLElement;
    expect(bar.getAttribute('aria-valuenow')).toBe('2');
    expect(bar.getAttribute('aria-valuemax')).toBe('16');
    // Per-token progress is not announced.
    expect(q('announcement')?.textContent).toContain('Generating 16 steps');
    expect(el.querySelector('[aria-live]:has([data-testid="output"])')).toBeNull();

    s.push({ type: 'completed', generatedSteps: 16, finishReason: 'steps' });
    await settle();
    expect(status()).toBe('Completed: 2 of 16');
    expect(q('announcement')?.textContent).toContain('Completed');
  });

  it('does not complete from the received step count alone', async () => {
    api.generateEnd = 'none';
    await generate();
    expect(status()).toContain('Failed');
    expect(q('failure')?.textContent).toContain('confirmed completion');
    expect(output()).toBe('hello.xy'); // partial text kept
  });

  it('keeps partial text when the connection breaks', async () => {
    const s = manualStream();
    button('Generate').click();
    await settle();
    s.push(started);
    s.push(step(0, 'a'));
    await settle();
    s.fail(new GenerationStreamError('The connection closed before the server finished (1 of 16 steps arrived).'));
    await settle();
    expect(status()).toBe('Failed after 1 of 16');
    expect(q('failure')?.textContent).toContain('connection closed');
    expect(output()).toBe('hello.a');
    expect(button('Copy full text').disabled).toBeFalse();
  });

  it('shows a server error event as a failure and keeps earlier text', async () => {
    api.generateEnd = 'error';
    await generate();
    expect(status()).toBe('Failed after 2 of 16');
    expect(q('failure')?.textContent).toContain('Generation failed');
    expect(output()).toBe('hello.xy');
  });

  it('cancels without a failure alert, keeps partial text and reports Cancelled', async () => {
    const s = manualStream();
    button('Generate').click();
    await settle();
    s.push(started);
    s.push(step(0, 'a'));
    await settle();
    button('Cancel').click();
    await settle();
    expect(status()).toBe('Cancelled after 1 of 16');
    expect(q('failure')).toBeNull();
    expect(el.querySelector('.alert-danger')).toBeNull();
    expect(output()).toBe('hello.a');
    expect(button('Copy full text').disabled).toBeFalse();
  });

  it('keeps a completion that was already accepted when Cancel comes later', async () => {
    await generate();
    expect(status()).toBe('Completed: 2 of 16');
    // Cancel is disabled after completion; calling the component method must not change the result.
    (fixture.componentInstance as unknown as { cancel(): void }).cancel();
    fixture.detectChanges();
    expect(status()).toBe('Completed: 2 of 16');
  });

  it('ignores late events and errors from a run that a newer run replaced', async () => {
    const first = manualStream();
    button('Generate').click();
    await settle();
    first.push(started);
    first.push(step(0, 'a'));
    await settle();

    const second = manualStream();
    button('Cancel').click();
    fixture.detectChanges();
    button('Generate').click();
    await settle();
    second.push(started);
    second.push(step(0, 'z'));
    await settle();

    first.push(step(1, 'LATE'));
    first.fail(new Error('late failure'));
    await settle();
    expect(output()).toBe('hello.z');
    expect(status()).toBe('Generating: 1 of 16');
    expect(q('failure')).toBeNull();
  });

  it('shows the captured prompt and settings even if the shared input changes', async () => {
    const s = manualStream();
    button('Generate').click();
    await settle();
    s.push(started);
    s.push(step(0, 'a'));
    await settle();
    await store.setText('other', true);
    fixture.detectChanges();
    expect(output()).toBe('hello.a');
    expect(q('run')?.textContent).toContain('Prompt “hello.”');
    s.push({ type: 'completed', generatedSteps: 16, finishReason: 'steps' });
    s.end();
    await settle();
    expect(output()).toBe('hello.a');
  });

  it('explains the context window with the server contextStart and excludes the newest token', async () => {
    api.generateSteps = ['x', 'y'];
    api.generateContextStarts = [2, 3]; // hello. is 6 characters; the window moves
    await generate();
    const text = q('context-text')?.textContent ?? '';
    const parts = Array.from(el.querySelectorAll('[data-testid="context-text"] span')).map((e) => e.textContent);
    expect(parts).toEqual(['hel', 'lo.x', 'y']);
    expect(text.replace(/\s+/g, '')).toBe('hello.xy');
    expect(q('context-explanation')?.textContent).toContain('earlier');
  });

  describe('copy', () => {
    it('copies the captured prompt plus the continuation exactly and reports success after the clipboard accepted it', async () => {
      api.generateSteps = [' ', 'b'];
      const write = spyOn(navigator.clipboard, 'writeText').and.resolveTo();
      await generate();
      button('Copy full text').click();
      await settle();
      expect(write).toHaveBeenCalledWith('hello. b');
      expect(q('feedback')?.textContent).toContain('Copied 8 characters');
      expect(q('announcement')?.textContent).toContain('Copied');
    });

    it('shows a readable message and a selectable fallback when the clipboard fails', async () => {
      spyOn(navigator.clipboard, 'writeText').and.rejectWith(new DOMException('denied', 'NotAllowedError'));
      await generate();
      button('Copy full text').click();
      await settle();
      expect(q('feedback')?.textContent).toContain('did not allow copying');
      expect(q('feedback')?.textContent).not.toContain('Copied');
      const box = el.querySelector('#g-manual') as HTMLTextAreaElement;
      expect(box.readOnly).toBeTrue();
      expect(box.value).toBe('hello.xy');
    });

    it('is not available while receiving, or with nothing generated', async () => {
      const s = manualStream();
      button('Generate').click();
      await settle();
      s.push(started);
      await settle();
      expect(button('Copy full text')).toBeUndefined();
      button('Cancel').click();
      await settle();
      expect(button('Copy full text').disabled).toBeTrue();
      expect(button('Use as prompt').disabled).toBeTrue();
    });
  });

  describe('use as prompt', () => {
    it('applies a result that fits without starting generation', async () => {
      api.generateSteps = ['x'];
      await store.setText('a', true); // one character; with one generated it is 2, within the limit of 4
      await generate();
      const before = api.generateRequests.length;
      button('Use as prompt').click();
      await settle();
      expect(store.text()).toBe('ax');
      expect(api.generateRequests.length).toBe(before);
      expect(q('preview')).toBeNull();
      expect(q('feedback')?.textContent).toContain('now the prompt');
    });

    it('needs an explicit preview and Apply for a result longer than the limit', async () => {
      await generate(); // hello.xy is 8 characters, the fixture limit is 4
      button('Use as prompt').click();
      await settle();
      expect(store.text()).toBe('hello.');
      const preview = q('preview');
      expect(preview?.textContent).toContain('first 4 are left out');
      expect(q('preview-text')?.textContent?.trim()).toBe('o.xy');
      button('Apply').click();
      await settle();
      expect(store.text()).toBe('o.xy');
      expect(q('preview')).toBeNull();
      expect(output()).toBe('hello.xy'); // the stored result is unchanged
      expect(api.generateRequests.length).toBe(1);
    });

    it('leaves the input unchanged when the preview is cancelled', async () => {
      await generate();
      button('Use as prompt').click();
      await settle();
      button('Cancel preview').click();
      await settle();
      expect(store.text()).toBe('hello.');
      expect(q('preview')).toBeNull();
      expect(output()).toBe('hello.xy');
    });
  });
});
