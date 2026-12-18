import { ComponentFixture, TestBed } from '@angular/core/testing';
import { Router, provideRouter } from '@angular/router';
import { NextResponse } from '../api/models';
import { StoriesApi } from '../api/stories-api.service';
import { App } from '../app';
import { routes } from '../app.routes';
import { StubApi, nextResponse } from '../testing/fixtures';
import { TOKENIZE_DEBOUNCE_MS } from '../tokens/tokens.store';
import { EXAMPLE_START, NextStore } from './next.store';

const el = (f: ComponentFixture<unknown>) => f.nativeElement as HTMLElement;
const q = (f: ComponentFixture<unknown>, sel: string) => el(f).querySelector(sel) as HTMLElement | null;
const qa = (f: ComponentFixture<unknown>, sel: string) => Array.from(el(f).querySelectorAll(sel)) as HTMLElement[];
const text = (f: ComponentFixture<unknown>, sel: string) => q(f, sel)?.textContent?.replace(/\s+/g, ' ').trim();

async function settle(f: ComponentFixture<unknown>, wait = TOKENIZE_DEBOUNCE_MS + 60): Promise<void> {
  await new Promise((r) => setTimeout(r, wait));
  await f.whenStable();
  f.detectChanges();
}

async function start(configure?: (api: StubApi) => void): Promise<{ f: ComponentFixture<App>; api: StubApi; store: NextStore }> {
  const api = new StubApi();
  configure?.(api);
  TestBed.configureTestingModule({ providers: [{ provide: StoriesApi, useValue: api }, provideRouter(routes)] });
  const f = TestBed.createComponent(App);
  await TestBed.inject(Router).navigateByUrl('/next');
  f.detectChanges();
  await f.whenStable();
  f.detectChanges();
  await settle(f, 50);
  return { f, api, store: TestBed.inject(NextStore) };
}

function type(f: ComponentFixture<unknown>, id: string, value: string): void {
  const input = q(f, '#' + id) as HTMLInputElement;
  input.value = value;
  input.dispatchEvent(new Event('input'));
  f.detectChanges();
}

describe('Next token screen', () => {
  it('starts with an example text and the defaults, and lists the candidates the server sent', async () => {
    const { f, api } = await start();
    expect((q(f, '#next-text') as HTMLTextAreaElement).value).toBe(EXAMPLE_START);
    expect((q(f, '#next-temperature') as HTMLInputElement).value).toBe('0.8');
    expect((q(f, '#next-topk') as HTMLInputElement).value).toBe('40');
    expect(api.nextCalls[0]).toEqual({ text: EXAMPLE_START, temperature: 0.8, topK: 40, candidates: 10, pickedTokenIds: [] });

    const rows = qa(f, '[data-testid=bar-row]');
    expect(rows.length).toBe(5);
    expect(rows[0].textContent).toContain('·girl');
    expect(rows[0].textContent).toContain('id 700');
    expect(rows[0].querySelector('[data-testid=bar-value]')?.textContent).toBe('30.00%');
    expect(text(f, '[data-testid=other-value]')).toBe('34.00%');
  });

  it('labels tokens excluded by top-k and half characters in words', async () => {
    const { f } = await start();
    const rows = qa(f, '[data-testid=bar-row]');
    expect(rows.map((r) => !!r.querySelector('[data-testid=excluded]'))).toEqual([false, false, false, true, true]);
    expect(rows[4].textContent).toContain('part of a character');
    expect(rows[3].textContent).toContain('excluded by top-k');
  });

  it('explains entropy in a sentence and shows the value', async () => {
    const { f } = await start();
    const t = text(f, '[data-testid=entropy]')!;
    expect(t).toContain('3.50 bits');
    expect(t).toContain('how undecided the model is');
    expect(el(f).textContent).toContain('divides the model');
    expect(el(f).textContent).toContain('keeps only the k most likely');
  });

  it('asks the server again when the temperature or top-k changes, after the debounce, and shows no-limit for 0', async () => {
    const { f, api } = await start();
    const before = api.nextCalls.length;
    type(f, 'next-temperature', '1.5');
    type(f, 'next-topk', '0');
    expect(api.nextCalls.length).toBe(before);
    await settle(f);
    expect(api.nextCalls.length).toBe(before + 1);
    expect(api.nextCalls.at(-1)).toEqual(jasmine.objectContaining({ temperature: 1.5, topK: 0 }));
    expect(text(f, '[data-testid=next-no-limit]')).toBe('no limit');
  });

  it('lists the candidate counts and passes the choice on', async () => {
    const { f, api } = await start();
    const select = q(f, '#next-candidates') as HTMLSelectElement;
    expect(Array.from(select.options).map((o) => o.value)).toEqual(['5', '10', '20', '30']);
    select.value = '5';
    select.dispatchEvent(new Event('change'));
    await settle(f);
    expect(api.nextCalls.at(-1)?.candidates).toBe(5);
  });

  it('reports an invalid setting and sends nothing until it is fixed', async () => {
    const { f, api } = await start();
    const before = api.nextCalls.length;
    type(f, 'next-temperature', '9');
    await settle(f);
    expect(text(f, '[data-testid=error-temperature]')).toContain('at most 2');
    expect(api.nextCalls.length).toBe(before);
    expect((q(f, '[data-testid=draw]') as HTMLButtonElement).disabled).toBeTrue();
    type(f, 'next-temperature', '1');
    await settle(f);
    expect(api.nextCalls.length).toBe(before + 1);
  });

  it('turns the counter into an error for a too-long text and sends nothing', async () => {
    const { f, api } = await start();
    const before = api.nextCalls.length;
    type(f, 'next-text', 'a'.repeat(2001));
    await settle(f);
    expect(text(f, '[data-testid=next-count]')).toContain('too long');
    expect(api.nextCalls.length).toBe(before);
  });

  it('picks a token by id, appends it through the server and updates the bars', async () => {
    const { f, api } = await start();
    (q(f, 'button[aria-label="Pick token ·dog, id 702"]') as HTMLButtonElement).click();
    await settle(f, 50);
    expect(api.nextCalls.at(-1)?.pickedTokenIds).toEqual([702]);
    expect(api.nextCalls.at(-1)?.text).toBe(EXAMPLE_START);
    expect((q(f, '#next-text') as HTMLTextAreaElement).value).toBe(EXAMPLE_START + ' p702');
    expect(text(f, '[data-testid=next-announcement]')).toContain("Picked token ' dog', id 702");
  });

  it('undoes the last pick and clears the text', async () => {
    const { f, api } = await start();
    expect((q(f, '[data-testid=undo]') as HTMLButtonElement).disabled).toBeTrue();
    (q(f, 'button[aria-label="Pick token ·girl, id 700"]') as HTMLButtonElement).click();
    await settle(f, 50);
    (q(f, 'button[aria-label="Pick token ·boy, id 701"]') as HTMLButtonElement).click();
    await settle(f, 50);
    expect(api.nextCalls.at(-1)?.pickedTokenIds).toEqual([700, 701]);

    (q(f, '[data-testid=undo]') as HTMLButtonElement).click();
    await settle(f, 50);
    expect(api.nextCalls.at(-1)?.pickedTokenIds).toEqual([700]);

    (q(f, '[data-testid=clear]') as HTMLButtonElement).click();
    await settle(f, 50);
    expect(api.nextCalls.at(-1)).toEqual(jasmine.objectContaining({ text: '', pickedTokenIds: [] }));
    expect((q(f, '#next-text') as HTMLTextAreaElement).value).toBe('');
  });

  it('typing after picks folds them into the typed text', async () => {
    const { f, api } = await start();
    (q(f, 'button[aria-label="Pick token ·girl, id 700"]') as HTMLButtonElement).click();
    await settle(f, 50);
    type(f, 'next-text', 'The girl');
    await settle(f);
    expect(api.nextCalls.at(-1)).toEqual(jasmine.objectContaining({ text: 'The girl', pickedTokenIds: [] }));
  });

  it('draws one token with the seed, marks it and keeps the options it came from until refreshed', async () => {
    const { f, api } = await start();
    type(f, 'next-seed', '7');
    (q(f, '[data-testid=draw]') as HTMLButtonElement).click();
    await settle(f, 50);
    expect(api.nextCalls.at(-1)?.draw).toEqual({ seed: 7 });
    expect((q(f, '#next-text') as HTMLTextAreaElement).value).toBe(EXAMPLE_START + ' p702');
    expect(text(f, '[data-testid=drawn]')).toContain('with probability 10.00%');
    const marked = qa(f, '[data-testid=bar-row]').find((r) => r.querySelector('[data-testid=marked]'));
    expect(marked?.textContent).toContain('drawn');
    expect(marked?.textContent).toContain('·dog');
    // Picking is off while these options belong to the previous text.
    expect((q(f, 'button[aria-label="Pick token ·girl, id 700"]') as HTMLButtonElement).disabled).toBeTrue();

    const before = api.nextCalls.length;
    (q(f, '[data-testid=refresh]') as HTMLButtonElement).click();
    await settle(f, 50);
    expect(api.nextCalls.length).toBe(before + 1);
    expect(api.nextCalls.at(-1)?.draw).toBeUndefined();
    expect(api.nextCalls.at(-1)?.pickedTokenIds).toEqual([702]);
    expect(q(f, '[data-testid=drawn]')).toBeNull();
  });

  it('draws the same token for the same text, settings and seed', async () => {
    const { store, api } = await start();
    store.setSetting('seed', '3');
    store.draw();
    await new Promise((r) => setTimeout(r, 20));
    const first = store.drawn();
    store.undo();
    await new Promise((r) => setTimeout(r, 20));
    store.draw();
    await new Promise((r) => setTimeout(r, 20));
    expect(store.drawn()).toEqual(first!);
    expect(api.nextCalls.filter((c) => c.draw).map((c) => c.draw)).toEqual([{ seed: 3 }, { seed: 3 }]);
  });

  it('shows a pending half character', async () => {
    const { f } = await start(
      (a) => (a.nextFn = (r) => Promise.resolve({ ...nextResponse(r), pendingBytes: 1 })),
    );
    expect(text(f, '[data-testid=pending]')).toContain('Waiting for the rest of a character: 1 byte');
  });

  it('shows an error with Retry when the API fails', async () => {
    const { f } = await start((a) => (a.nextFn = () => Promise.reject(new Error('down'))));
    expect(text(f, '[data-testid=next-error]')).toContain('down');
  });

  it('disables the controls when the API is unavailable', async () => {
    const { f } = await start((a) => (a.statusResult = { available: false, problems: [], howToFix: [] }));
    expect((q(f, '#next-text') as HTMLTextAreaElement).disabled).toBeTrue();
    expect((q(f, '[data-testid=draw]') as HTMLButtonElement).disabled).toBeTrue();
  });

  it('never lets an older answer replace a newer one', async () => {
    const { store, api } = await start();
    const resolvers: Record<string, (r: NextResponse) => void> = {};
    api.nextFn = (r) => new Promise((resolve) => (resolvers[r.text] = resolve));
    store.setText('old', true);
    store.setText('new', true);
    resolvers['new'](nextResponse({ text: 'new', temperature: 0.8, topK: 40, candidates: 10, pickedTokenIds: [] }));
    await new Promise((r) => setTimeout(r));
    resolvers['old']?.(nextResponse({ text: 'old', temperature: 0.8, topK: 40, candidates: 10, pickedTokenIds: [] }));
    await new Promise((r) => setTimeout(r));
    expect(store.response()?.textSoFar).toBe('new');
  });
});
