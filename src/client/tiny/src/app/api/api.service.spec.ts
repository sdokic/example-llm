import { HttpErrorResponse, provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { TestBed } from '@angular/core/testing';
import { ApiError, ApiService, errorMessage, problemMessage } from './api.service';
import { GenerationStreamError } from './generation-events';
import { GenerateEvent } from './models';

describe('ApiService', () => {
  let api: ApiService;
  let http: HttpTestingController;

  beforeEach(() => {
    TestBed.configureTestingModule({ providers: [provideHttpClient(), provideHttpClientTesting()] });
    api = TestBed.inject(ApiService);
    http = TestBed.inject(HttpTestingController);
  });

  afterEach(() => http.verify());

  it('gets the model and weights', () => {
    api.getModel().subscribe();
    api.getWeights().subscribe();
    expect(http.expectOne('/api/model').request.method).toBe('GET');
    expect(http.expectOne('/api/weights').request.method).toBe('GET');
  });

  it('posts the text to /api/forward', () => {
    api.forward('hi').subscribe();
    const req = http.expectOne('/api/forward');
    expect(req.request.method).toBe('POST');
    expect(req.request.body).toEqual({ text: 'hi' });
    req.flush({});
  });

  it('maps a ProblemDetails 400 to its message', () => {
    let message = '';
    api.forward('X').subscribe({ error: (e) => (message = errorMessage(e)) });
    http
      .expectOne('/api/forward')
      .flush({ errors: { text: ['Character X is not allowed.'] } }, { status: 400, statusText: 'Bad Request' });
    expect(message).toBe('Character X is not allowed.');
  });

  it('explains an unreachable API', () => {
    expect(errorMessage(new HttpErrorResponse({ status: 0 }))).toContain('not reachable');
  });

  it('falls back when the body is not ProblemDetails', () => {
    expect(problemMessage(null, 'fallback')).toBe('fallback');
  });

  describe('generate', () => {
    const enc = new TextEncoder();
    const started = { type: 'started', streamVersion: 2, totalSteps: 2, contextLength: 16 };
    const step = (n: number) => ({ type: 'step', step: n, token: n, text: 'a', probabilities: [], contextStart: 0 });
    const completed = { type: 'completed', generatedSteps: 2, finishReason: 'steps' };
    const line = (o: unknown) => JSON.stringify(o) + '\n';
    const streamOf = (...chunks: string[]) =>
      new ReadableStream<Uint8Array>({
        start(c) {
          for (const chunk of chunks) c.enqueue(enc.encode(chunk));
          c.close();
        },
      });

    it('asks for stream version 2 and yields typed events from fragmented chunks', async () => {
      const second = line(step(1));
      const spy = spyOn(globalThis, 'fetch').and.resolveTo(
        new Response(streamOf(line(started) + line(step(0)) + second.slice(0, 5), second.slice(5) + line(completed)), {
          status: 200,
        }),
      );
      const events: GenerateEvent[] = [];
      for await (const e of api.generate({ prompt: 'hi', seed: 3, steps: 2 })) events.push(e);
      expect(events.map((e) => e.type)).toEqual(['started', 'step', 'step', 'completed']);
      const [url, init] = spy.calls.mostRecent().args as [string, RequestInit];
      expect(url).toBe('/api/generate');
      expect(JSON.parse(init.body as string)).toEqual({ prompt: 'hi', seed: 3, steps: 2, streamVersion: 2 });
    });

    it('fails when the connection ends without a terminal event, after the steps already arrived', async () => {
      spyOn(globalThis, 'fetch').and.resolveTo(
        new Response(streamOf(line(started) + line(step(0)) + line(step(1))), { status: 200 }),
      );
      const events: GenerateEvent[] = [];
      let failure: unknown = null;
      try {
        for await (const e of api.generate({ prompt: 'hi', steps: 2 })) events.push(e);
      } catch (e) {
        failure = e;
      }
      expect(events.length).toBe(3);
      expect(failure).toBeInstanceOf(GenerationStreamError);
    });

    it('fails on a line that is not JSON', async () => {
      spyOn(globalThis, 'fetch').and.resolveTo(new Response(streamOf(line(started) + 'not json\n'), { status: 200 }));
      await expectAsync(
        (async () => {
          for await (const e of api.generate({ prompt: 'hi', steps: 2 })) void e;
        })(),
      ).toBeRejectedWithError(GenerationStreamError, /not valid JSON/);
    });

    it('throws the server message on a 400', async () => {
      spyOn(globalThis, 'fetch').and.resolveTo(
        new Response(JSON.stringify({ errors: { steps: ['Steps must be between 1 and 64.'] } }), { status: 400 }),
      );
      await expectAsync(api.generate({ prompt: 'hi', steps: 0 }).next()).toBeRejectedWith(
        new ApiError('Steps must be between 1 and 64.'),
      );
    });
  });
});
