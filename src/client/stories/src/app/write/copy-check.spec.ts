import { ComponentFixture, TestBed } from '@angular/core/testing';
import { Router, provideRouter } from '@angular/router';
import { CopyCheckResponse } from '../api/models';
import { ApiUnavailableError, StoriesApi } from '../api/stories-api.service';
import { App } from '../app';
import { routes } from '../app.routes';
import { StubApi, streamOf } from '../testing/fixtures';
import { CopyCheckStore } from './copy-check.store';
import { segmentsFor } from './copy-segments';

const el = (f: ComponentFixture<unknown>) => f.nativeElement as HTMLElement;
const q = (f: ComponentFixture<unknown>, sel: string) => el(f).querySelector(sel) as HTMLElement | null;
const qa = (f: ComponentFixture<unknown>, sel: string) => Array.from(el(f).querySelectorAll(sel)) as HTMLElement[];
const text = (f: ComponentFixture<unknown>, sel: string) => q(f, sel)?.textContent?.replace(/\s+/g, ' ').trim();

function result(overrides: Partial<CopyCheckResponse> = {}): CopyCheckResponse {
  return { textLength: 20, windowChars: 40, windows: 100, matchingWindows: 6, longestPassage: 43, longestPassageText: ' liked to play with his toys', copiedRanges: [], ...overrides };
}

async function start(configure?: (api: StubApi) => void): Promise<{ f: ComponentFixture<App>; api: StubApi; store: CopyCheckStore }> {
  const api = new StubApi();
  configure?.(api);
  TestBed.configureTestingModule({ providers: [{ provide: StoriesApi, useValue: api }, provideRouter(routes)] });
  const f = TestBed.createComponent(App);
  await TestBed.inject(Router).navigateByUrl('/write');
  f.detectChanges();
  await f.whenStable();
  f.detectChanges();
  return { f, api, store: TestBed.inject(CopyCheckStore) };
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

async function check(f: ComponentFixture<unknown>): Promise<void> {
  (q(f, '[data-testid=check-copy]') as HTMLButtonElement).click();
  await f.whenStable();
  await new Promise((r) => setTimeout(r));
  f.detectChanges();
}

describe('segmentsFor', () => {
  it('cuts text at the ranges and marks the copied pieces', () => {
    expect(segmentsFor('abcdefghij', [{ start: 2, length: 3 }, { start: 7, length: 2 }])).toEqual([
      { text: 'ab', copied: false },
      { text: 'cde', copied: true },
      { text: 'fg', copied: false },
      { text: 'hi', copied: true },
      { text: 'j', copied: false },
    ]);
  });

  it('keeps UTF-16 positions: an emoji before the range takes two units, and nothing is converted', () => {
    const text = '😀, once upon';
    const start = text.indexOf('once');
    expect(start).toBe(4);
    const parts = segmentsFor(text, [{ start, length: 4 }]);
    expect(parts.map((p) => p.text)).toEqual(['😀, ', 'once', ' upon']);
    expect(parts[1].copied).toBeTrue();
    expect(parts.map((p) => p.text).join('')).toBe(text);
  });

  it('applies an offset for a story that follows the prompt, and clips ranges at the edges', () => {
    const parts = segmentsFor('story text', [{ start: 3, length: 10 }], 5); // checked text started 5 characters earlier
    expect(parts).toEqual([
      { text: 'story te', copied: true }, // checked-text positions 5 to 12 are story positions 0 to 7
      { text: 'xt', copied: false },
    ]);
    expect(segmentsFor('abc', [{ start: 10, length: 4 }])).toEqual([{ text: 'abc', copied: false }]);
    expect(segmentsFor('', [{ start: 0, length: 3 }])).toEqual([]);
  });
});

describe('Check for copying on Write', () => {
  it('is not offered before a run', async () => {
    const { f } = await start();
    expect(q(f, '[data-testid=copy-check]')).toBeNull();
  });

  it('is offered after a run, sends the story without the prompt and shows the counts and the longest passage', async () => {
    const { f, api } = await start((a) => {
      a.events = streamOf([' a little', ' dog']);
      a.copyCheckFn = () => Promise.resolve(result({ copiedRanges: [{ start: 0, length: 9 }] }));
    });
    await write(f, 'Once upon');
    expect(q(f, '[data-testid=copy-check]')).not.toBeNull();
    await check(f);

    expect(api.copyCheckCalls).toEqual([{ text: ' a little dog', windowChars: null }]);
    expect(text(f, '[data-testid=copy-counts]')).toContain('6 of 100 windows found, longest copied passage 43 characters');
    expect(text(f, '[data-testid=copy-counts]')).toContain('1 passage underlined');
    expect(q(f, '[data-testid=copy-longest]')?.textContent).toBe(' liked to play with his toys');
    expect(text(f, '[data-testid=copy-result]')).toContain('A hit is information, not a failure');
    expect(text(f, '[data-testid=copy-result]')).toContain('A window is 40 characters');
  });

  it('underlines the copied passage inside the story, keeping the text exact', async () => {
    const { f } = await start((a) => {
      a.events = streamOf([' a little', ' dog']);
      a.copyCheckFn = () => Promise.resolve(result({ copiedRanges: [{ start: 3, length: 6 }] }));
    });
    await write(f, 'Once');
    await check(f);

    const marks = qa(f, '[data-testid=story-text] mark.copied');
    expect(marks.length).toBe(1);
    expect(marks[0].textContent).toBe('little');
    expect(q(f, '[data-testid=story-text]')?.textContent).toBe(' a little dog');
    expect(getComputedStyle(marks[0]).textDecorationLine).toContain('underline'); // not only a color
  });

  it('can include the prompt, and then marks inside both', async () => {
    const { f, api } = await start((a) => {
      a.events = streamOf([' a little', ' dog']);
      a.copyCheckFn = () => Promise.resolve(result({ copiedRanges: [{ start: 2, length: 6 }] })); // "ce a l" of "Once a little dog"
    });
    await write(f, 'Once');
    const box = q(f, '#copy-include-prompt') as HTMLInputElement;
    box.checked = true;
    box.dispatchEvent(new Event('change'));
    f.detectChanges();
    await check(f);

    expect(api.copyCheckCalls[0].text).toBe('Once a little dog');
    expect(qa(f, '[data-testid=prompt-text] mark.copied').map((m) => m.textContent)).toEqual(['ce']);
    expect(qa(f, '[data-testid=story-text] mark.copied').map((m) => m.textContent)).toEqual([' a l']);
    expect(q(f, '[data-testid=prompt-text]')?.textContent).toBe('Once');
  });

  it('gives the same marks when run twice', async () => {
    const { f } = await start((a) => {
      a.events = streamOf([' a little', ' dog']);
      a.copyCheckFn = () => Promise.resolve(result({ copiedRanges: [{ start: 3, length: 6 }] }));
    });
    await write(f);
    await check(f);
    const first = qa(f, 'mark.copied').map((m) => m.textContent);
    await check(f);
    expect(qa(f, 'mark.copied').map((m) => m.textContent)).toEqual(first);
  });

  it('drops the marks when a new run changes the text', async () => {
    const { f, api } = await start((a) => {
      a.events = streamOf([' a little', ' dog']);
      a.copyCheckFn = () => Promise.resolve(result({ copiedRanges: [{ start: 3, length: 6 }] }));
    });
    await write(f);
    await check(f);
    expect(qa(f, 'mark.copied').length).toBe(1);
    api.events = streamOf([' something', ' else']);
    await write(f);
    expect(qa(f, 'mark.copied').length).toBe(0);
    expect(q(f, '[data-testid=copy-result]')).toBeNull();
  });

  it('cuts a story longer than the limit and says so', async () => {
    const long = 'x'.repeat(5000);
    const { f, api } = await start((a) => (a.events = streamOf([long])));
    await write(f);
    await check(f);
    expect(api.copyCheckCalls[0].text.length).toBe(4000);
    expect(text(f, '[data-testid=copy-cut]')).toContain('only its first 4,000 characters were checked');
  });

  it('shows the command when the slice is unavailable, and an error when the check fails', async () => {
    const { f, api } = await start((a) => {
      a.events = streamOf([' a']);
      a.copyCheckFn = () => Promise.reject(new ApiUnavailableError('The training slice was not found.', 'slice-unavailable'));
    });
    await write(f);
    await check(f);
    expect(text(f, '[data-testid=copy-unavailable]')).toContain('The training slice was not found.');
    expect(text(f, '[data-testid=copy-unavailable]')).toContain('make-slices');

    api.copyCheckFn = () => Promise.reject(new Error('boom'));
    await check(f);
    expect(text(f, '[data-testid=copy-failed]')).toBe('boom');
  });

  it('ignores an older answer that arrives after a newer one', async () => {
    const { f, store } = await start((a) => (a.events = streamOf([' a little', ' dog'])));
    await write(f);
    const api = TestBed.inject(StoriesApi) as unknown as StubApi;
    const resolvers: ((r: CopyCheckResponse) => void)[] = [];
    api.copyCheckFn = () => new Promise((resolve) => resolvers.push(resolve));
    const first = store.check();
    store.state.set('idle'); // allow a second check while the first is still waiting
    const second = store.check();
    resolvers[1](result({ matchingWindows: 2 }));
    await second;
    resolvers[0](result({ matchingWindows: 9 }));
    await first;
    expect(store.result()?.matchingWindows).toBe(2);
  });
});
