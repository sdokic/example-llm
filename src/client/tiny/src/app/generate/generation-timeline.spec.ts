import { ComponentFixture, TestBed } from '@angular/core/testing';
import { ApiService } from '../api/api.service';
import { GenerateEvent, GenerateRequest } from '../api/models';
import { ModelStore } from '../state/model.store';
import { StubApi } from '../testing/stub-api';
import { Generate } from './generate';
import { TIMELINE_PAGE } from './generation-timeline';

/** Case 018: the timeline inside a generation run. The stub model has a 4-character context and 4 tokens. */
describe('Generation timeline', () => {
  let fixture: ComponentFixture<Generate>;
  let api: StubApi;
  let el: HTMLElement;
  let store: ModelStore;

  const probs = [0.1, 0.6, 0.3, 0];
  function events(count: number, finish = true): GenerateEvent[] {
    const out: GenerateEvent[] = [{ type: 'started', streamVersion: 2, totalSteps: count, contextLength: 4 }];
    for (let i = 0; i < count; i++) {
      out.push({ type: 'step', step: i, token: i % 3, text: ['a', 'b', ' '][i % 3], probabilities: probs, contextStart: 0 });
    }
    if (finish) out.push({ type: 'completed', generatedSteps: count, finishReason: 'steps' });
    return out;
  }
  function serve(list: GenerateEvent[]): void {
    api.generate = async function* (request: GenerateRequest) {
      api.generateRequests.push(request);
      yield* list;
    };
  }

  beforeEach(async () => {
    api = new StubApi();
    await TestBed.configureTestingModule({
      imports: [Generate],
      providers: [{ provide: ApiService, useValue: api }],
    }).compileComponents();
    store = TestBed.inject(ModelStore);
    await store.load();
    store.text.set('ab');
    fixture = TestBed.createComponent(Generate);
    el = fixture.nativeElement;
    fixture.detectChanges();
  });

  const button = (text: string) =>
    Array.from(el.querySelectorAll('button')).find((b) => b.textContent?.trim() === text) as HTMLButtonElement;
  const entries = () => Array.from(el.querySelectorAll<HTMLElement>('[data-testid="timeline-entry"]'));
  const q = (id: string) => el.querySelector(`[data-testid="${id}"]`);
  async function settle(): Promise<void> {
    await fixture.whenStable();
    await new Promise((r) => setTimeout(r));
    fixture.detectChanges();
  }
  async function generate(): Promise<void> {
    button('Generate').click();
    await settle();
  }
  async function select(i: number): Promise<void> {
    entries()[i].querySelector('button')?.click();
    await settle();
  }

  it('has no timeline before a run, then one entry per step with every probability as text', async () => {
    expect(q('timeline')).toBeNull();
    serve(events(3));
    await generate();
    expect(entries().length).toBe(3);
    const first = entries()[0].textContent as string;
    expect(first).toContain('Step 0');
    expect(first).toContain('60%');
    expect(first).toContain('others (');
    expect(first).toContain('chosen although “b” was more likely');
    expect(entries()[1].textContent).not.toContain('chosen although');
  });

  it('shows the full distribution, window and produced text for a selected step, with no new request', async () => {
    serve(events(3));
    await generate();
    const requests = api.generateRequests.length;
    await select(2);
    expect(el.querySelectorAll('[data-testid="detail-table"] tbody tr').length).toBe(4);
    expect(q('detail-produced')?.textContent).toBe('ab ');
    expect(q('detail-window')?.textContent).toBe('abab');
    expect(api.generateRequests.length).toBe(requests);
  });

  it('Show in pipeline sets the prompt to a window that fits, and never generates', async () => {
    serve(events(3));
    await generate();
    const requests = api.generateRequests.length;
    await select(2);
    const setText = spyOn(store, 'setText').and.resolveTo();
    button('Show in pipeline').click();
    await settle();
    expect(setText).toHaveBeenCalledOnceWith('abab', true);
    expect(api.generateRequests.length).toBe(requests);
  });

  it('Show in pipeline explains instead of truncating when the window is longer than the limit', async () => {
    serve(events(4));
    await generate();
    await select(3); // window 'ab' + 'ab ' = 5 characters
    const setText = spyOn(store, 'setText').and.resolveTo();
    button('Show in pipeline').click();
    await settle();
    expect(setText).not.toHaveBeenCalled();
    expect(q('timeline-notice')?.textContent).toContain('prompt holds 4');
  });

  it('keeps steps after a failure and clears them when a new run starts', async () => {
    serve([...events(2, false), { type: 'error', code: 'generation_failed', message: 'Boom' }]);
    await generate();
    expect(entries().length).toBe(2);
    expect(q('failure')?.textContent).toContain('Boom');
    serve(events(1));
    await generate();
    expect(entries().length).toBe(1);
  });

  it('gives equal timelines for two runs with the same input', async () => {
    serve(events(4));
    await generate();
    const first = entries().map((e) => e.textContent);
    await generate();
    expect(entries().map((e) => e.textContent)).toEqual(first);
  });

  it('renders a bounded page for long runs and reaches the rest with Show earlier', async () => {
    const count = TIMELINE_PAGE + 10;
    (fixture.componentInstance as unknown as { steps: { set(v: number): void } }).steps.set(count);
    serve(events(count));
    await generate();
    expect(entries().length).toBe(TIMELINE_PAGE);
    expect(entries()[0].textContent).toContain(`Step ${count - TIMELINE_PAGE}`);
    button('Show earlier').click();
    await settle();
    expect(entries()[0].textContent).toContain('Step 0');
  });
});
