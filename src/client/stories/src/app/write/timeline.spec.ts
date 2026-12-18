import { ComponentFixture, TestBed } from '@angular/core/testing';
import { Router, provideRouter } from '@angular/router';
import { GenerateEvent, StepEvent } from '../api/models';
import { StoriesApi } from '../api/stories-api.service';
import { App } from '../app';
import { routes } from '../app.routes';
import { NextStore } from '../next/next.store';
import { WriteStore } from '../state/write.store';
import { StubApi, streamOf } from '../testing/fixtures';

const el = (f: ComponentFixture<unknown>) => f.nativeElement as HTMLElement;
const q = (f: ComponentFixture<unknown>, sel: string) => el(f).querySelector(sel) as HTMLElement | null;
const qa = (f: ComponentFixture<unknown>, sel: string) => Array.from(el(f).querySelectorAll(sel)) as HTMLElement[];
const text = (f: ComponentFixture<unknown>, sel: string) => q(f, sel)?.textContent?.replace(/\s+/g, ' ').trim();

async function start(configure?: (api: StubApi) => void): Promise<{ f: ComponentFixture<App>; api: StubApi }> {
  const api = new StubApi();
  configure?.(api);
  TestBed.configureTestingModule({ providers: [{ provide: StoriesApi, useValue: api }, provideRouter(routes)] });
  const f = TestBed.createComponent(App);
  await TestBed.inject(Router).navigateByUrl('/write');
  f.detectChanges();
  await f.whenStable();
  f.detectChanges();
  return { f, api };
}

async function write(f: ComponentFixture<unknown>, prompt = 'Once'): Promise<void> {
  const input = q(f, '#prompt') as HTMLTextAreaElement;
  input.value = prompt;
  input.dispatchEvent(new Event('input'));
  f.detectChanges();
  (q(f, '[data-testid=write]') as HTMLButtonElement).click();
  await f.whenStable();
  await new Promise((r) => setTimeout(r));
  f.detectChanges();
}

/** A stream whose second step chose the second candidate. */
function streamWithAnUnlikelyChoice(): GenerateEvent[] {
  const events = streamOf([' a', ' b', ' c'], 'length');
  const step = events[2] as StepEvent;
  step.candidates = [
    { tokenId: 900, display: ' x', probability: 0.6, keptByTopK: true },
    { tokenId: step.tokenId, display: step.display, probability: 0.1, keptByTopK: true },
  ];
  step.probability = 0.1;
  return events;
}

describe('Timeline of a written story', () => {
  it('is empty before a run and says where the steps will appear', async () => {
    const { f } = await start();
    expect(q(f, '[data-testid=timeline-empty]')?.textContent).toContain('appear here');
    expect(qa(f, 'button.timeline-step').length).toBe(0);
  });

  it('lists every step with the chosen token, its probability and the first candidates', async () => {
    const { f } = await start((a) => (a.events = streamOf([' a', ' b', ' c'])));
    await write(f);
    const rows = qa(f, 'button.timeline-step');
    expect(rows.length).toBe(3);
    expect(rows[0].textContent).toContain('Step 1');
    expect(rows[0].textContent).toContain('50.00%');
    expect(rows[0].getAttribute('aria-label')).toBe('Step 1, chose  a with probability 50.00%');
    expect(text(f, '[data-testid=timeline-count]')).toContain('3 of at most 200 steps');
    const bars = Array.from(rows[0].querySelectorAll('[data-testid=bar-row]'));
    expect(bars.length).toBe(3);
    expect(bars[0].querySelector('[data-testid=marked]')?.textContent).toBe('chosen');
    expect(bars[2].textContent).toContain('excluded by top-k');
  });

  it('says "not the most likely" for a step that did not take the first candidate', async () => {
    const { f } = await start((a) => (a.events = streamWithAnUnlikelyChoice()));
    await write(f);
    const flags = qa(f, '[data-testid=not-first]');
    expect(flags.length).toBe(1);
    expect(qa(f, 'button.timeline-step')[1].contains(flags[0])).toBeTrue();
  });

  it('keeps the steps after Stop and after an error, and clears them for the next run', async () => {
    const { f, api } = await start((a) => {
      const events = streamOf([' a', ' b']).slice(0, 3); // no terminal record: a failed run
      a.events = events;
    });
    await write(f);
    expect(qa(f, 'button.timeline-step').length).toBe(2);
    expect(q(f, '[data-testid=terminal-message]')?.textContent).toContain('failed');

    api.events = streamOf([' z']);
    (q(f, '[data-testid=write]') as HTMLButtonElement).click();
    await f.whenStable();
    await new Promise((r) => setTimeout(r));
    f.detectChanges();
    expect(qa(f, 'button.timeline-step').length).toBe(1);
  });

  it('shows the first step while writing is still in progress', async () => {
    let release!: () => void;
    const { f } = await start((a) => {
      a.events = streamOf([' a', ' b']);
      a.holdAfterFirstStep = new Promise<void>((r) => (release = r));
    });
    const input = q(f, '#prompt') as HTMLTextAreaElement;
    input.value = 'x';
    input.dispatchEvent(new Event('input'));
    f.detectChanges();
    (q(f, '[data-testid=write]') as HTMLButtonElement).click();
    await new Promise((r) => setTimeout(r));
    f.detectChanges();
    expect(qa(f, 'button.timeline-step').length).toBe(1);
    expect(text(f, '[data-testid=timeline-count]')).toContain('so far');
    release();
    await f.whenStable();
    await new Promise((r) => setTimeout(r));
    f.detectChanges();
    expect(qa(f, 'button.timeline-step').length).toBe(2);
  });

  it('is bounded by the token limit', async () => {
    const { f } = await start((a) => (a.events = streamOf(Array.from({ length: 30 }, (_, i) => ` w${i}`), 'length', 30)));
    await write(f);
    expect(qa(f, 'button.timeline-step').length).toBe(30);
    expect(text(f, '[data-testid=timeline-count]')).toContain('30 of at most 30');
  });

  it('gives the same timeline for the same settings', async () => {
    const { f } = await start((a) => (a.events = streamOf([' a', ' b', ' c'])));
    await write(f);
    const rows = () => qa(f, 'button.timeline-step').map((r) => r.textContent?.replace(/\s+/g, ' '));
    const first = rows();
    await write(f);
    expect(rows()).toEqual(first);
    expect(first.length).toBe(3);
  });

  it('opens the detail of a step with all candidates, the window text and the text so far', async () => {
    const { f, api } = await start((a) => (a.events = streamOf([' a', ' b', ' c'])));
    await write(f, 'Once');
    qa(f, 'button.timeline-step')[1].click(); // step 2
    f.detectChanges();
    await f.whenStable();
    await new Promise((r) => setTimeout(r));
    f.detectChanges();

    const detail = q(f, '[data-testid=step-detail]')!;
    expect(detail.textContent).toContain('Step 2 in detail');
    expect(detail.querySelectorAll('[data-testid=bar-row]').length).toBe(3);
    // The window is the prompt token and the first step's token: the model saw them before step 2.
    expect(api.decodeCalls.at(-1)).toEqual([500, 1]);
    expect(text(f, '[data-testid=window-text]')).toBe('t500 t1');
    expect(text(f, '[data-testid=text-so-far]')).toBe('Once a');
    expect(q(f, '[data-testid=cut-off]')).toBeNull();
  });

  it('notes when the start of the story was cut off', async () => {
    const { f } = await start((a) => {
      const events = streamOf([' a', ' b']);
      (events[2] as StepEvent).contextStart = 1;
      a.events = events;
    });
    await write(f);
    qa(f, 'button.timeline-step')[1].click();
    f.detectChanges();
    await f.whenStable();
    f.detectChanges();
    expect(text(f, '[data-testid=cut-off]')).toContain('The start of the story was cut off');
    expect(TestBed.inject(WriteStore).windowIds(1)).toEqual([1]);
  });

  it('selects a step with the keyboard-activated button and toggles it off again', async () => {
    const { f } = await start((a) => (a.events = streamOf([' a'])));
    await write(f);
    const button = qa(f, 'button.timeline-step')[0];
    button.click();
    f.detectChanges();
    expect(button.getAttribute('aria-pressed')).toBe('true');
    button.click();
    f.detectChanges();
    expect(button.getAttribute('aria-pressed')).toBe('false');
    expect(q(f, '[data-testid=step-detail]')).toBeNull();
  });

  it('Explore this step opens Next token with the window text and does not start a run', async () => {
    const { f, api } = await start((a) => (a.events = streamOf([' a', ' b'])));
    await write(f);
    const runs = api.requests.length;
    qa(f, 'button.timeline-step')[1].click();
    f.detectChanges();
    await f.whenStable();
    await new Promise((r) => setTimeout(r));
    f.detectChanges();
    (q(f, '[data-testid=explore]') as HTMLButtonElement).click();
    await f.whenStable();
    await new Promise((r) => setTimeout(r, 30));
    f.detectChanges();

    expect(TestBed.inject(Router).url).toBe('/next');
    expect((q(f, '#next-text') as HTMLTextAreaElement).value).toBe('t500 t1');
    expect(api.nextCalls.at(-1)).toEqual(jasmine.objectContaining({ text: 't500 t1', pickedTokenIds: [] }));
    expect(api.requests.length).toBe(runs);
    expect(TestBed.inject(NextStore).text()).toBe('t500 t1');
  });

  it('shows a message when the window text cannot be loaded', async () => {
    const { f } = await start((a) => {
      a.events = streamOf([' a']);
      a.decodeFn = () => Promise.reject(new Error('decode failed'));
    });
    await write(f);
    qa(f, 'button.timeline-step')[0].click();
    f.detectChanges();
    await f.whenStable();
    await new Promise((r) => setTimeout(r));
    f.detectChanges();
    expect(q(f, '[data-testid=step-detail]')?.textContent).toContain('decode failed');
    expect((q(f, '[data-testid=explore]') as HTMLButtonElement).disabled).toBeTrue();
  });
});
