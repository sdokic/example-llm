import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { TestBed } from '@angular/core/testing';
import { MODEL, STATUS_OK, streamOf } from '../testing/fixtures';
import { GenerateEvent, GenerateRequest } from './models';
import {
  ApiHttpError,
  ApiUnavailableError,
  ApiUnreachableError,
  ApiValidationError,
  FETCH,
  StoriesApi,
} from './stories-api.service';

const REQUEST: GenerateRequest = { prompt: 'Once', temperature: 0.8, topK: 40, seed: 42, maxTokens: 5, candidates: 0 };

function ndjson(events: GenerateEvent[]): Response {
  return new Response(events.map((e) => JSON.stringify(e)).join('\n') + '\n', {
    headers: { 'Content-Type': 'application/x-ndjson' },
  });
}

function problem(status: number, body: object): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/problem+json' } });
}

describe('StoriesApi', () => {
  let http: HttpTestingController;
  let fetchFn: jasmine.Spy;
  let api: StoriesApi;

  beforeEach(() => {
    fetchFn = jasmine.createSpy('fetch');
    TestBed.configureTestingModule({
      providers: [provideHttpClient(), provideHttpClientTesting(), { provide: FETCH, useValue: fetchFn }],
    });
    http = TestBed.inject(HttpTestingController);
    api = TestBed.inject(StoriesApi);
  });

  afterEach(() => http.verify());

  async function collect(): Promise<GenerateEvent[]> {
    const out: GenerateEvent[] = [];
    for await (const e of api.generate(REQUEST, new AbortController().signal)) out.push(e);
    return out;
  }

  it('reads status and the model (with capabilities) from their URLs', async () => {
    const status = api.status();
    http.expectOne('/api/stories/status').flush(STATUS_OK);
    expect((await status).available).toBeTrue();

    const model = api.model();
    http.expectOne('/api/stories/model').flush(MODEL);
    const m = await model;
    expect(m.capabilities.generation.maxTokens.max).toBe(512);
    expect(m.capabilities.generation.maxPromptChars).toBe(2000);
  });

  it('maps a network failure to ApiUnreachableError and a 503 to ApiUnavailableError', async () => {
    const down = api.status();
    http.expectOne('/api/stories/status').error(new ProgressEvent('error'));
    await expectAsync(down).toBeRejectedWithError(ApiUnreachableError, /did not answer/);

    const none = api.model();
    http.expectOne('/api/stories/model').flush({ code: 'weights-missing', detail: 'No model.' }, { status: 503, statusText: 'x' });
    const e = await none.catch((x: unknown) => x);
    expect(e).toBeInstanceOf(ApiUnavailableError);
    expect((e as ApiUnavailableError).code).toBe('weights-missing');

    const odd = api.model();
    http.expectOne('/api/stories/model').flush({}, { status: 500, statusText: 'x' });
    await expectAsync(odd).toBeRejectedWithError(ApiHttpError);
  });

  it('posts the request as JSON and yields the validated events', async () => {
    fetchFn.and.resolveTo(ndjson(streamOf(['Once', ' upon'])));
    const events = await collect();
    expect(events.map((e) => e.type)).toEqual(['started', 'step', 'step', 'completed']);
    const [url, init] = fetchFn.calls.mostRecent().args;
    expect(url).toBe('/api/stories/generate');
    expect(init.method).toBe('POST');
    expect(JSON.parse(init.body)).toEqual(REQUEST);
  });

  it('maps 400 to field errors, 503 busy to ApiUnavailableError and a refused connection to ApiUnreachableError', async () => {
    fetchFn.and.resolveTo(problem(400, { title: 'Invalid', errors: { topK: ['too big'] } }));
    const v = await collect().catch((x: unknown) => x);
    expect(v).toBeInstanceOf(ApiValidationError);
    expect((v as ApiValidationError).fieldErrors).toEqual({ topK: ['too big'] });

    fetchFn.and.resolveTo(problem(503, { code: 'busy', detail: 'Busy.' }));
    const b = await collect().catch((x: unknown) => x);
    expect(b).toBeInstanceOf(ApiUnavailableError);
    expect((b as ApiUnavailableError).code).toBe('busy');

    fetchFn.and.rejectWith(new TypeError('Failed to fetch'));
    await expectAsync(collect()).toBeRejectedWithError(ApiUnreachableError);
  });

  it('rethrows an abort as it is, not as unreachable', async () => {
    const controller = new AbortController();
    controller.abort();
    fetchFn.and.rejectWith(new DOMException('aborted', 'AbortError'));
    const out = api.generate(REQUEST, controller.signal);
    await expectAsync(out.next()).toBeRejectedWithError(/aborted/);
  });

  it('posts tokenize text as JSON and builds the vocabulary URL from offset, limit and query', async () => {
    fetchFn.and.callFake(async () => new Response(JSON.stringify({ tokens: [], total: 0, items: [] })));
    const signal = new AbortController().signal;

    await api.tokenize('Once upon', signal);
    let [url, init] = fetchFn.calls.mostRecent().args;
    expect(url).toBe('/api/stories/tokenize');
    expect(init.method).toBe('POST');
    expect(JSON.parse(init.body)).toEqual({ text: 'Once upon' });

    await api.vocabulary({ offset: 50, limit: 50, query: '' }, signal);
    [url, init] = fetchFn.calls.mostRecent().args;
    expect(url).toBe('/api/stories/vocabulary?offset=50&limit=50');
    expect(init.method).toBe('GET');

    await api.vocabulary({ offset: 0, limit: 50, query: 'a b' }, signal);
    expect(fetchFn.calls.mostRecent().args[0]).toBe('/api/stories/vocabulary?offset=0&limit=50&query=a+b');
  });

  it('maps tokenize and vocabulary failures to typed errors and rethrows aborts', async () => {
    const signal = new AbortController().signal;
    fetchFn.and.resolveTo(problem(400, { errors: { text: ['Too long.'] } }));
    const v = await api.tokenize('x', signal).catch((x: unknown) => x);
    expect(v).toBeInstanceOf(ApiValidationError);
    expect((v as ApiValidationError).fieldErrors['text']).toEqual(['Too long.']);

    fetchFn.and.resolveTo(problem(503, { code: 'weights-missing', detail: 'No model.' }));
    await expectAsync(api.vocabulary({ offset: 0, limit: 50, query: '' }, signal)).toBeRejectedWithError(ApiUnavailableError);

    fetchFn.and.rejectWith(new TypeError('Failed to fetch'));
    await expectAsync(api.tokenize('x', signal)).toBeRejectedWithError(ApiUnreachableError);

    const aborted = new AbortController();
    aborted.abort();
    fetchFn.and.rejectWith(new DOMException('aborted', 'AbortError'));
    await expectAsync(api.tokenize('x', aborted.signal)).toBeRejectedWithError(/aborted/);
  });

  it('posts next-token and decode requests as JSON to their URLs', async () => {
    fetchFn.and.callFake(async () => new Response(JSON.stringify({ candidates: [], text: '' })));
    const signal = new AbortController().signal;
    const request = { text: 'Once', temperature: 0.8, topK: 40, candidates: 10, pickedTokenIds: [5], draw: { seed: 3 } };

    await api.next(request, signal);
    let [url, init] = fetchFn.calls.mostRecent().args;
    expect(url).toBe('/api/stories/next');
    expect(init.method).toBe('POST');
    expect(JSON.parse(init.body)).toEqual(request);

    await api.decode([1, 2, 3], signal);
    [url, init] = fetchFn.calls.mostRecent().args;
    expect(url).toBe('/api/stories/decode');
    expect(JSON.parse(init.body)).toEqual({ tokenIds: [1, 2, 3] });
  });

  it('maps next-token failures to typed errors', async () => {
    const signal = new AbortController().signal;
    const request = { text: '', temperature: 0.8, topK: 40, candidates: 10, pickedTokenIds: [] };
    fetchFn.and.resolveTo(problem(400, { errors: { candidates: ['Too many.'] } }));
    const v = await api.next(request, signal).catch((x: unknown) => x);
    expect((v as ApiValidationError).fieldErrors['candidates']).toEqual(['Too many.']);

    fetchFn.and.rejectWith(new TypeError('Failed to fetch'));
    await expectAsync(api.next(request, signal)).toBeRejectedWithError(ApiUnreachableError);
  });

  it('reads the training run and posts the copy check', async () => {
    fetchFn.and.callFake(async () => new Response(JSON.stringify({ available: true, run: null })));
    const signal = new AbortController().signal;
    await api.trainingRun(signal);
    let [url, init] = fetchFn.calls.mostRecent().args;
    expect(url).toBe('/api/stories/training-run');
    expect(init.method).toBe('GET');

    await api.copyCheck('some story', null, signal);
    [url, init] = fetchFn.calls.mostRecent().args;
    expect(url).toBe('/api/stories/copy-check');
    expect(JSON.parse(init.body)).toEqual({ text: 'some story' });
    await api.copyCheck('some story', 60, signal);
    expect(JSON.parse(fetchFn.calls.mostRecent().args[1].body)).toEqual({ text: 'some story', windowChars: 60 });
  });

  it('maps a missing slice (503 slice-unavailable) to an unavailable error with its code', async () => {
    fetchFn.and.resolveTo(problem(503, { code: 'slice-unavailable', detail: 'No slice.' }));
    const e = await api.copyCheck('x', null, new AbortController().signal).catch((x: unknown) => x);
    expect(e).toBeInstanceOf(ApiUnavailableError);
    expect((e as ApiUnavailableError).code).toBe('slice-unavailable');
  });
});
