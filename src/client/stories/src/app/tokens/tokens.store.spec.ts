import { fakeAsync, flushMicrotasks, TestBed, tick } from '@angular/core/testing';
import { TokenizeResponse } from '../api/models';
import { ApiUnreachableError, ApiValidationError, StoriesApi } from '../api/stories-api.service';
import { ModelStore } from '../state/model.store';
import { StubApi, token, tokenizeResponse, vocabularyItem } from '../testing/fixtures';
import { TokenDetailStore } from './token-detail.store';
import { TOKENIZE_DEBOUNCE_MS, TokensStore } from './tokens.store';
import { VocabularyStore } from './vocabulary.store';

function setup() {
  const api = new StubApi();
  TestBed.configureTestingModule({ providers: [{ provide: StoriesApi, useValue: api }] });
  const models = TestBed.inject(ModelStore);
  return { api, models, tokens: TestBed.inject(TokensStore), detail: TestBed.inject(TokenDetailStore), vocab: TestBed.inject(VocabularyStore) };
}

async function ready() {
  const s = setup();
  await s.models.load();
  return s;
}

describe('TokensStore', () => {
  it('waits for the debounce, then shows the server tokens', fakeAsync(() => {
    const { api, tokens } = setup();
    tokens.setText('Once upon');
    expect(tokens.state()).toBe('loading');
    tick(TOKENIZE_DEBOUNCE_MS - 1);
    expect(api.tokenizeCalls).toEqual([]);
    tick(1);
    flushMicrotasks();
    expect(api.tokenizeCalls).toEqual(['Once upon']);
    expect(tokens.state()).toBe('ready');
    expect(tokens.result()?.tokens.map((t) => t.display)).toEqual(['Once', ' upon']);
    expect(tokens.roundTrip()).toBeTrue();
  }));

  it('sends only the last text of a burst of typing', fakeAsync(() => {
    const { api, tokens } = setup();
    for (const text of ['O', 'On', 'Onc', 'Once']) {
      tokens.setText(text);
      tick(100);
    }
    tick(TOKENIZE_DEBOUNCE_MS);
    flushMicrotasks();
    expect(api.tokenizeCalls).toEqual(['Once']);
  }));

  it('cancels the request in flight when the text changes', fakeAsync(() => {
    const { api, tokens } = setup();
    const signals: AbortSignal[] = [];
    api.tokenizeFn = (_text, signal) => {
      signals.push(signal);
      return new Promise<TokenizeResponse>(() => undefined);
    };
    tokens.setText('first');
    tick(TOKENIZE_DEBOUNCE_MS);
    expect(signals[0].aborted).toBeFalse();
    tokens.setText('second');
    expect(signals[0].aborted).toBeTrue();
  }));

  it('never lets an older response overwrite a newer one', fakeAsync(() => {
    const { api, tokens } = setup();
    const resolvers: Record<string, (r: TokenizeResponse) => void> = {};
    api.tokenizeFn = (text) => new Promise<TokenizeResponse>((resolve) => (resolvers[text] = resolve));
    tokens.setText('old text');
    tick(TOKENIZE_DEBOUNCE_MS);
    tokens.setText('new text');
    tick(TOKENIZE_DEBOUNCE_MS);
    // The newer answer arrives first, then the older one that should have been cancelled.
    resolvers['new text'](tokenizeResponse('new text'));
    flushMicrotasks();
    resolvers['old text'](tokenizeResponse('old text'));
    flushMicrotasks();
    expect(tokens.result()?.decoded).toBe('new text');
    expect(tokens.state()).toBe('ready');
  }));

  it('shows an empty state for empty text, without a request or an error', fakeAsync(() => {
    const { api, tokens } = setup();
    tokens.setText('abc');
    tick(TOKENIZE_DEBOUNCE_MS);
    flushMicrotasks();
    tokens.setText('');
    tick(TOKENIZE_DEBOUNCE_MS);
    expect(tokens.state()).toBe('empty');
    expect(tokens.result()).toBeNull();
    expect(tokens.error()).toBeNull();
    expect(api.tokenizeCalls.length).toBe(1);
  }));

  it('sends nothing for a text over the limit and shows the counter as an error', async () => {
    const { api, tokens } = await ready();
    tokens.setText('a'.repeat(2001));
    expect(tokens.tooLong()).toBeTrue();
    await new Promise((r) => setTimeout(r, TOKENIZE_DEBOUNCE_MS + 50));
    expect(api.tokenizeCalls).toEqual([]);
    tokens.setText('a'.repeat(2000));
    expect(tokens.tooLong()).toBeFalse();
  });

  it('flags a decoded text that differs from the input', fakeAsync(() => {
    const { api, tokens } = setup();
    api.tokenizeFn = (text) => Promise.resolve(tokenizeResponse(text, 'something else'));
    tokens.setText('abc');
    tick(TOKENIZE_DEBOUNCE_MS);
    flushMicrotasks();
    expect(tokens.roundTrip()).toBeFalse();
  }));

  it('maps a server 400 to the text field and a network failure to an error with Retry', fakeAsync(() => {
    const { api, tokens } = setup();
    api.tokenizeFn = () => Promise.reject(new ApiValidationError('Invalid', { text: ['Text is too long.'] }));
    tokens.setText('abc');
    tick(TOKENIZE_DEBOUNCE_MS);
    flushMicrotasks();
    expect(tokens.fieldError()).toBe('Text is too long.');

    api.tokenizeFn = () => Promise.reject(new ApiUnreachableError('down'));
    tokens.setText('abcd');
    tick(TOKENIZE_DEBOUNCE_MS);
    flushMicrotasks();
    expect(tokens.state()).toBe('failed');
    expect(tokens.error()).toBe('down');
    expect(tokens.fieldError()).toBeNull();

    api.tokenizeFn = (text) => Promise.resolve(tokenizeResponse(text));
    tokens.retry();
    tick(TOKENIZE_DEBOUNCE_MS);
    flushMicrotasks();
    expect(tokens.state()).toBe('ready');
  }));

  it('keeps the selection while its token is still in the text and clears it otherwise', fakeAsync(() => {
    const { tokens, detail } = setup();
    tokens.setText('Once upon');
    tick(TOKENIZE_DEBOUNCE_MS);
    flushMicrotasks();
    detail.select(tokens.result()!.tokens[0], 'text'); // id 300 "Once"
    tokens.setText('Once upon a');
    tick(TOKENIZE_DEBOUNCE_MS);
    flushMicrotasks();
    expect(detail.selectedId()).toBe(300);

    detail.select(tokens.result()!.tokens[1], 'text'); // id 301 " upon"
    tokens.setText('Once');
    tick(TOKENIZE_DEBOUNCE_MS);
    flushMicrotasks();
    expect(detail.selectedId()).toBeNull();
    expect(detail.detail()).toBeNull();
  }));

  it('does not clear a selection that came from the vocabulary when the text changes', fakeAsync(() => {
    const { tokens, detail } = setup();
    detail.select(token(65, 'A'), 'vocabulary');
    tokens.setText('hello');
    tick(TOKENIZE_DEBOUNCE_MS);
    flushMicrotasks();
    expect(detail.selectedId()).toBe(65);
  }));
});

describe('TokenDetailStore', () => {
  it('loads the two parts of a learned token and lets a part be selected in turn', async () => {
    const { api, detail } = await ready();
    detail.select(token(300, ' dog'), 'text');
    await new Promise((r) => setTimeout(r));
    const d = detail.detail()!;
    expect(d.left?.id).toBe(298);
    expect(d.right?.id).toBe(299);
    expect(api.vocabularyCalls.every((c) => c.query !== '')).toBeTrue();

    detail.select(d.left!, 'part');
    await new Promise((r) => setTimeout(r));
    expect(detail.selectedId()).toBe(298);
    expect(detail.detail()?.left?.id).toBe(296);
  });

  it('does not ask the server about base bytes or the end token', async () => {
    const { api, detail } = await ready();
    detail.select(token(65, 'A'), 'text');
    detail.select(token(256, '<|endoftext|>'), 'text');
    await new Promise((r) => setTimeout(r));
    expect(api.vocabularyCalls).toEqual([]);
    expect(detail.detail()?.kind).toBe('end');
  });
});

describe('VocabularyStore', () => {
  it('loads the first page of 50 and pages forward and back', async () => {
    const { api, vocab } = await ready();
    vocab.start();
    await new Promise((r) => setTimeout(r));
    expect(api.vocabularyCalls[0]).toEqual({ offset: 0, limit: 50, query: '' });
    expect(vocab.page()?.items.length).toBe(50);
    expect(vocab.pageCount()).toBe(82);
    expect(vocab.hasPrevious()).toBeFalse();

    vocab.next();
    await new Promise((r) => setTimeout(r));
    expect(vocab.page()?.items[0].id).toBe(50);
    expect(vocab.pageNumber()).toBe(2);
    vocab.previous();
    await new Promise((r) => setTimeout(r));
    expect(vocab.page()?.items[0].id).toBe(0);
  });

  it('searches after the debounce, back at page one, and reports the match count', async () => {
    const { api, vocab } = await ready();
    vocab.start();
    await new Promise((r) => setTimeout(r));
    vocab.next();
    await new Promise((r) => setTimeout(r));
    vocab.setQuery('t30');
    expect(vocab.offset()).toBe(0);
    await new Promise((r) => setTimeout(r, TOKENIZE_DEBOUNCE_MS + 50));
    expect(api.vocabularyCalls.at(-1)).toEqual({ offset: 0, limit: 50, query: 't30' });
    expect(vocab.total()).toBeGreaterThan(0);
    expect(vocab.page()?.items.every((i) => i.display.includes('t30'))).toBeTrue();
  });

  it('goes to the page that holds an id, and refuses ids outside the vocabulary', async () => {
    const { vocab } = await ready();
    expect(vocab.gotoId('130')).toBeTrue();
    await new Promise((r) => setTimeout(r));
    expect(vocab.offset()).toBe(100);
    expect(vocab.page()?.items.some((i) => i.id === 130)).toBeTrue();

    expect(vocab.gotoId('4096')).toBeFalse();
    expect(vocab.gotoError()).toContain('0 to 4,095');
    expect(vocab.gotoId('abc')).toBeFalse();
    expect(vocab.gotoId('1.5')).toBeFalse();
  });

  it('ignores a page that was superseded', async () => {
    const { api, vocab } = await ready();
    const resolvers: (() => void)[] = [];
    api.vocabularyFn = (q) =>
      new Promise((resolve) => resolvers.push(() => resolve({ total: 1, offset: q.offset, limit: q.limit, items: [vocabularyItem(q.offset)] })));
    vocab.gotoId('100'); // offset 100
    vocab.gotoId('200'); // offset 200
    resolvers[1]();
    await new Promise((r) => setTimeout(r));
    resolvers[0]();
    await new Promise((r) => setTimeout(r));
    expect(vocab.page()?.items[0].id).toBe(200);
  });
});
