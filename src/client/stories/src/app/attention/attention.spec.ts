import { ComponentFixture, TestBed } from '@angular/core/testing';
import { Router, provideRouter } from '@angular/router';
import { AttentionResponse } from '../api/models';
import { ApiUnreachableError, ApiValidationError, StoriesApi } from '../api/stories-api.service';
import { App } from '../app';
import { routes } from '../app.routes';
import { StubApi, attentionResponse } from '../testing/fixtures';
import { TOKENIZE_DEBOUNCE_MS } from '../tokens/tokens.store';
import { AttentionStore, EXAMPLES } from './attention.store';

const el = (f: ComponentFixture<unknown>) => f.nativeElement as HTMLElement;
const q = (f: ComponentFixture<unknown>, sel: string) => el(f).querySelector(sel) as HTMLElement | null;
const qa = (f: ComponentFixture<unknown>, sel: string) => Array.from(el(f).querySelectorAll(sel)) as HTMLElement[];
const text = (f: ComponentFixture<unknown>, sel: string) => q(f, sel)?.textContent?.replace(/\s+/g, ' ').trim();

async function settle(f: ComponentFixture<unknown>, wait = TOKENIZE_DEBOUNCE_MS + 60): Promise<void> {
  await new Promise((r) => setTimeout(r, wait));
  await f.whenStable();
  f.detectChanges();
}

async function start(configure?: (api: StubApi) => void): Promise<{ f: ComponentFixture<App>; api: StubApi; store: AttentionStore }> {
  const api = new StubApi();
  configure?.(api);
  TestBed.configureTestingModule({ providers: [{ provide: StoriesApi, useValue: api }, provideRouter(routes)] });
  const f = TestBed.createComponent(App);
  await TestBed.inject(Router).navigateByUrl('/attention');
  f.detectChanges();
  await f.whenStable();
  f.detectChanges();
  await settle(f, 50);
  return { f, api, store: TestBed.inject(AttentionStore) };
}

function type(f: ComponentFixture<unknown>, id: string, value: string): void {
  const input = q(f, '#' + id) as HTMLInputElement;
  input.value = value;
  input.dispatchEvent(new Event('input'));
  f.detectChanges();
}

describe('Attention screen', () => {
  it('starts with the dog story, asks for block 1 and shows one tile per head', async () => {
    const { f, api } = await start();
    expect((q(f, '#attention-text') as HTMLTextAreaElement).value).toBe(EXAMPLES[0].text);
    expect(api.attentionCalls).toEqual([{ text: EXAMPLES[0].text, block: 0 }]);
    expect(qa(f, '[data-testid=head-tile]').length).toBe(3);
    expect(qa(f, '[data-testid=head-tile] canvas').length).toBe(3);
    expect(qa(f, '[data-testid=head-label]').map((l) => l.textContent?.trim())).toEqual([
      'mostly attends to the first token',
      'mostly attends to the previous token',
      'spread over several tokens',
    ]);
  });

  it('offers the blocks of the model description and asks again for another block', async () => {
    const { f, api } = await start();
    const select = q(f, '#attention-block') as HTMLSelectElement;
    expect(Array.from(select.options).map((o) => o.textContent?.trim())).toEqual(['Block 1 of 4', 'Block 2 of 4', 'Block 3 of 4', 'Block 4 of 4']);
    select.value = '2';
    select.dispatchEvent(new Event('change'));
    await settle(f, 50);
    expect(api.attentionCalls.at(-1)).toEqual({ text: EXAMPLES[0].text, block: 2 });
    expect(text(f, '#grid-heading')).toBe('Block 3: one heatmap per head');
  });

  it('shows the token strip, the legend with the masked triangle, and the rough-label note from the API', async () => {
    const { f } = await start();
    expect(qa(f, '[data-testid=token-strip] button').length).toBe(9);
    expect(text(f, '[data-testid=legend-masked]')).toBe('hatched: cannot look ahead');
    expect(text(f, '[data-testid=legend]')).toContain('weight 0');
    expect(text(f, '[data-testid=rule-note]')).toContain('Head labels are rough');
    expect(text(f, '[data-testid=rule-note]')).toContain('first-token: more than half on the first token');
    expect(text(f, '[data-testid=rule-note]')).toContain('hard to interpret');
  });

  it('counts characters and tokens against the model limit', async () => {
    const { f } = await start();
    const t = text(f, '[data-testid=attention-count]')!;
    expect(t).toContain('38 / 2,000 characters');
    expect(t).toContain('9 / 128 tokens');
    expect(t).toContain('at most');
  });

  it('selects a word: outlines its row in every head and lists what it attends to most', async () => {
    const { f, api } = await start();
    const calls = api.attentionCalls.length;
    qa(f, '[data-testid=token-strip] button')[6].click(); // " It"
    f.detectChanges();
    expect(qa(f, '[data-testid=row-outline]').length).toBe(4); // three heads and the large view of the selected head
    expect(qa(f, '[data-testid=token-strip] button')[6].getAttribute('aria-pressed')).toBe('true');
    expect(text(f, '[data-testid=attention-announcement]')).toBe("Selected token 7, 'It'.");
    // Head 1 is selected by default and attends only to the first token.
    const top = text(f, '[data-testid=top-attended]')!;
    expect(top).toContain('Token 7, It');
    expect(top).toContain('weight 1.0000');
    expect(api.attentionCalls.length).toBe(calls); // selecting never asks the server
  });

  it('selects a row by clicking a cell of a head, and the head with it', async () => {
    const { f, store } = await start();
    const canvas = qa(f, '[data-testid=head-tile] canvas')[1];
    const box = canvas.getBoundingClientRect();
    canvas.dispatchEvent(new MouseEvent('click', { bubbles: true, clientX: box.left + 2, clientY: box.top + 24 * 3 + 2 })); // row 3
    f.detectChanges();
    expect(store.selectedRow()).toBe(3);
    expect(store.selectedHead()).toBe(1);
  });

  it('opens a head large from its button, with the summary, and reads a cell with the arrow keys', async () => {
    const { f, store } = await start();
    expect(text(f, '[data-testid=no-head]')).toBe('Select a head to open it large.');
    (qa(f, '.head-button')[1] as HTMLButtonElement).click();
    f.detectChanges();
    expect(store.selectedHead()).toBe(1);
    expect(text(f, '[data-testid=detail-summary]')).toContain('Head 2 of block 1: mostly attends to the previous token');

    const grid = q(f, '[data-testid=detail-grid]')!;
    expect(grid.getAttribute('tabindex')).toBe('0');
    store.selectRow(2);
    grid.dispatchEvent(new Event('focus'));
    f.detectChanges();
    const press = (key: string) => {
      grid.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true }));
      f.detectChanges();
    };
    press('ArrowRight');
    press('ArrowRight');
    press('ArrowRight'); // cannot go past the diagonal
    expect(text(f, '[data-testid=cell-sentence]')).toBe('Token 3, ran, attends to token 3, ran, with weight 0.0000.');
    press('ArrowLeft');
    expect(text(f, '[data-testid=cell-sentence]')).toBe('Token 3, ran, attends to token 2, dog, with weight 1.0000.');
    expect(q(f, '[data-testid=focus-cell]')).not.toBeNull();
  });

  it('has a table of the same numbers for the selected head, paged', async () => {
    const long = 'a b c d e f g h i j k l m n o p q r s t u v w x y z a b c';
    const { f } = await start();
    type(f, 'attention-text', long);
    await settle(f);
    (qa(f, '.head-button')[0] as HTMLButtonElement).click();
    f.detectChanges();
    expect(q(f, '[data-testid=attention-table]')).toBeNull();
    (q(f, '[data-testid=table-toggle]') as HTMLButtonElement).click();
    f.detectChanges();
    expect(qa(f, '[data-testid=attention-table] tbody tr').length).toBe(16);
    expect(text(f, '[data-testid=table-page]')).toBe('Page 1 of 2');
    expect(text(f, '[data-testid=attention-table] tbody tr:first-child td:nth-child(2)')).toBe('1.0000');
    expect(text(f, '[data-testid=attention-table] tbody tr:first-child td:nth-child(3)')).toBe('–'); // above the diagonal
    qa(f, 'nav[aria-label="Table pages"] button')[1].click();
    f.detectChanges();
    expect(qa(f, '[data-testid=attention-table] tbody tr').length).toBe(13);
  });

  it('fills the box from the examples and sends the text', async () => {
    const { f, api } = await start();
    qa(f, '[aria-label="Example texts"] button')[1].click();
    await settle(f, 50);
    expect(api.attentionCalls.at(-1)?.text).toBe(EXAMPLES[1].text);
  });

  it('shows an empty state for empty text', async () => {
    const { f, api } = await start();
    const calls = api.attentionCalls.length;
    type(f, 'attention-text', '');
    await settle(f);
    expect(q(f, '[data-testid=attention-empty]')).not.toBeNull();
    expect(qa(f, '[data-testid=head-tile]').length).toBe(0);
    expect(api.attentionCalls.length).toBe(calls);
  });

  it('turns the counter into an error for too long a text and sends nothing', async () => {
    const { f, api } = await start();
    const calls = api.attentionCalls.length;
    type(f, 'attention-text', 'a'.repeat(2001));
    await settle(f);
    expect(text(f, '[data-testid=attention-count]')).toContain('too long');
    expect(api.attentionCalls.length).toBe(calls);
  });

  it('shows the server message when the text has too many tokens', async () => {
    const { f } = await start();
    const api = TestBed.inject(StoriesApi) as unknown as StubApi;
    api.attentionFn = () => Promise.reject(new ApiValidationError('Invalid', { text: ['The text is 130 tokens long; the model can look at 128 at most.'] }));
    type(f, 'attention-text', 'many words');
    await settle(f);
    expect(text(f, '[data-testid=attention-field-error]')).toContain('130 tokens long');
  });

  it('shows an error with Retry when the API fails', async () => {
    const { f } = await start((a) => (a.attentionFn = () => Promise.reject(new ApiUnreachableError('down'))));
    expect(text(f, '[data-testid=attention-error]')).toContain('down');
  });

  it('disables the controls when the API is unavailable', async () => {
    const { f } = await start((a) => (a.statusResult = { available: false, problems: [], howToFix: [] }));
    expect((q(f, '#attention-text') as HTMLTextAreaElement).disabled).toBeTrue();
  });
});

describe('AttentionStore', () => {
  it('sends only the last text of a burst, after the debounce', async () => {
    const { store, api } = await start();
    const before = api.attentionCalls.length;
    for (const t of ['a', 'a b', 'a b c']) store.setText(t);
    await new Promise((r) => setTimeout(r, TOKENIZE_DEBOUNCE_MS + 60));
    expect(api.attentionCalls.slice(before)).toEqual([{ text: 'a b c', block: 0 }]);
  });

  it('cancels the request in flight when the text changes', async () => {
    const { store, api } = await start();
    const signals: AbortSignal[] = [];
    api.attentionFn = (_t, _b, signal) => {
      signals.push(signal);
      return new Promise<AttentionResponse>(() => undefined);
    };
    store.setText('one', true);
    store.setText('two', true);
    expect(signals[0].aborted).toBeTrue();
    expect(signals[1].aborted).toBeFalse();
  });

  it('never lets an older answer replace a newer one', async () => {
    const { store, api } = await start();
    const resolvers: Record<string, (r: AttentionResponse) => void> = {};
    api.attentionFn = (text) => new Promise((resolve) => (resolvers[text] = resolve));
    store.setText('old text', true);
    store.setText('new text', true);
    resolvers['new text'](attentionResponse('new text'));
    await new Promise((r) => setTimeout(r));
    resolvers['old text']?.(attentionResponse('old text'));
    await new Promise((r) => setTimeout(r));
    expect(store.tokens().map((t) => t.display)).toEqual(['new', ' text']);
  });

  it('asks nothing when the selection changes, and nothing for a text and block it has already answered', async () => {
    const { store, api } = await start();
    const calls = api.attentionCalls.length;
    store.selectRow(2);
    store.selectHead(1);
    store.selectRow(null);
    expect(api.attentionCalls.length).toBe(calls);

    store.setBlock(1);
    await new Promise((r) => setTimeout(r, 20));
    store.setBlock(0);
    await new Promise((r) => setTimeout(r, 20));
    expect(api.attentionCalls.length).toBe(calls + 1); // block 2 was new, block 1 came from the cache
  });

  it('keeps the selected word when the block changes and clears it when the text changes', async () => {
    const { store } = await start();
    store.selectRow(5);
    store.setBlock(1);
    await new Promise((r) => setTimeout(r, 20));
    expect(store.selectedRow()).toBe(5);
    store.setText('one two', true);
    await new Promise((r) => setTimeout(r, 20));
    expect(store.selectedRow()).toBeNull();
  });

  it('drops a selected word that is past the end of a shorter answer for the same text', async () => {
    const { store, api } = await start();
    store.selectRow(8);
    api.attentionFn = (text, block) => Promise.resolve({ ...attentionResponse(text, block), tokenCount: 3, tokens: attentionResponse(text, block).tokens.slice(0, 3) });
    store.setBlock(2);
    await new Promise((r) => setTimeout(r, 20));
    expect(store.selectedRow()).toBeNull();
  });

  it('lists the five largest weights of the selected row, largest first', async () => {
    const { store } = await start();
    store.selectHead(2); // spread: 1/(row+1) everywhere
    store.selectRow(7);
    const top = store.topAttended();
    expect(top.length).toBe(5);
    expect(top.map((t) => t.index)).toEqual([0, 1, 2, 3, 4]); // equal weights: lowest index first
    store.selectHead(0);
    expect(store.topAttended()[0]).toEqual(jasmine.objectContaining({ index: 0, weight: 1 }));
  });
});
