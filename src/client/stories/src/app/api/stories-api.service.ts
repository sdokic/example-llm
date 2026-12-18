import { HttpClient, HttpErrorResponse } from '@angular/common/http';
import { Injectable, InjectionToken, inject } from '@angular/core';
import { firstValueFrom } from 'rxjs';
import { checkedGenerateEvents } from './generation-events';
import {
  AttentionResponse,
  CopyCheckResponse,
  DecodeResponse,
  GenerateEvent,
  GenerateRequest,
  NextRequest,
  NextResponse,
  StoriesModel,
  StoriesStatus,
  TokenizeResponse,
  TrainingRunResponse,
  VocabularyQuery,
  VocabularyResponse,
} from './models';
import { readNdjson } from './ndjson';

/** The browser's fetch, replaceable in tests. */
export const FETCH = new InjectionToken<typeof fetch>('FETCH', {
  providedIn: 'root',
  factory: () => (input, init) => globalThis.fetch(input, init),
});

/** The API did not answer at all (not started, wrong port, network down). */
export class ApiUnreachableError extends Error {}

/** The API answered 400: every invalid field is named. */
export class ApiValidationError extends Error {
  constructor(
    message: string,
    readonly fieldErrors: Record<string, string[]>,
  ) {
    super(message);
  }
}

/** The API answered 503: no usable model (`unavailable`) or too many generations (`busy`). */
export class ApiUnavailableError extends Error {
  constructor(
    message: string,
    readonly code: string,
  ) {
    super(message);
  }
}

/** Any other failure status. */
export class ApiHttpError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

interface ProblemBody {
  title?: string;
  detail?: string;
  code?: string;
  errors?: Record<string, string[]>;
}

/** Builds every URL of the stories API and turns failures into typed errors. Components never build URLs. */
@Injectable({ providedIn: 'root' })
export class StoriesApi {
  private readonly http = inject(HttpClient);
  private readonly fetchFn = inject(FETCH);

  static readonly statusUrl = '/api/stories/status';
  static readonly modelUrl = '/api/stories/model';
  static readonly generateUrl = '/api/stories/generate';
  static readonly attentionUrl = '/api/stories/attention';
  static readonly trainingRunUrl = '/api/stories/training-run';
  static readonly copyCheckUrl = '/api/stories/copy-check';
  static readonly nextUrl = '/api/stories/next';
  static readonly decodeUrl = '/api/stories/decode';
  static readonly tokenizeUrl = '/api/stories/tokenize';
  static readonly vocabularyUrl = '/api/stories/vocabulary';

  status(): Promise<StoriesStatus> {
    return this.get<StoriesStatus>(StoriesApi.statusUrl);
  }

  model(): Promise<StoriesModel> {
    return this.get<StoriesModel>(StoriesApi.modelUrl);
  }

  /** Cuts text into tokens on the server. Aborting `signal` rejects with the abort error. */
  tokenize(text: string, signal: AbortSignal): Promise<TokenizeResponse> {
    return this.fetchJson<TokenizeResponse>(
      StoriesApi.tokenizeUrl,
      { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text }) },
      signal,
    );
  }

  /** The attention weights of one block for a text: one matrix per head, from one forward pass. */
  attention(text: string, block: number, signal: AbortSignal): Promise<AttentionResponse> {
    return this.fetchJson<AttentionResponse>(
      StoriesApi.attentionUrl,
      { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text, block }) },
      signal,
    );
  }

  /** The recorded training run. `available` is false (with the reason and commands) when its files are missing. */
  trainingRun(signal: AbortSignal): Promise<TrainingRunResponse> {
    return this.fetchJson<TrainingRunResponse>(StoriesApi.trainingRunUrl, { method: 'GET' }, signal);
  }

  /** Which windows of the text also occur in the training slice. */
  copyCheck(text: string, windowChars: number | null, signal: AbortSignal): Promise<CopyCheckResponse> {
    return this.fetchJson<CopyCheckResponse>(
      StoriesApi.copyCheckUrl,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(windowChars === null ? { text } : { text, windowChars }),
      },
      signal,
    );
  }

  /** The distribution of the next token after a text and picked tokens, optionally with one seeded draw. */
  next(request: NextRequest, signal: AbortSignal): Promise<NextResponse> {
    return this.fetchJson<NextResponse>(
      StoriesApi.nextUrl,
      { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(request) },
      signal,
    );
  }

  /** The text of a token sequence, for example the window the model saw at one step. */
  decode(tokenIds: number[], signal: AbortSignal): Promise<DecodeResponse> {
    return this.fetchJson<DecodeResponse>(
      StoriesApi.decodeUrl,
      { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ tokenIds }) },
      signal,
    );
  }

  /** One page of the vocabulary. `query` is a text fragment or an exact id; empty means all tokens. */
  vocabulary(q: VocabularyQuery, signal: AbortSignal): Promise<VocabularyResponse> {
    const params = new URLSearchParams({ offset: String(q.offset), limit: String(q.limit) });
    if (q.query !== '') params.set('query', q.query);
    return this.fetchJson<VocabularyResponse>(`${StoriesApi.vocabularyUrl}?${params}`, { method: 'GET' }, signal);
  }

  /** Streams the validated events of one generation. Aborting `signal` ends it without a terminal record. */
  async *generate(request: GenerateRequest, signal: AbortSignal): AsyncGenerator<GenerateEvent> {
    let response: Response;
    try {
      response = await this.fetchFn(StoriesApi.generateUrl, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Accept: 'application/x-ndjson' },
        body: JSON.stringify(request),
        signal,
      });
    } catch (e) {
      if (signal.aborted) throw e;
      throw new ApiUnreachableError(`The stories API did not answer (${StoriesApi.generateUrl}).`);
    }
    if (!response.ok) throw await this.failure(response);
    if (!response.body) throw new ApiHttpError('The server sent no response body.', response.status);
    yield* checkedGenerateEvents(readNdjson(response.body));
  }

  private async fetchJson<T>(url: string, init: RequestInit, signal: AbortSignal): Promise<T> {
    let response: Response;
    try {
      response = await this.fetchFn(url, { ...init, signal });
    } catch (e) {
      if (signal.aborted) throw e;
      throw new ApiUnreachableError(`The stories API did not answer (${url}).`);
    }
    if (!response.ok) throw await this.failure(response);
    return (await response.json()) as T;
  }

  private async get<T>(url: string): Promise<T> {
    try {
      return await firstValueFrom(this.http.get<T>(url));
    } catch (e) {
      if (e instanceof HttpErrorResponse) {
        if (e.status === 0) throw new ApiUnreachableError(`The stories API did not answer (${url}).`);
        const body = (e.error ?? {}) as ProblemBody;
        if (e.status === 503) throw new ApiUnavailableError(body.detail ?? body.title ?? 'Unavailable.', body.code ?? 'unavailable');
        throw new ApiHttpError(body.detail ?? body.title ?? `HTTP ${e.status}`, e.status);
      }
      throw e;
    }
  }

  private async failure(response: Response): Promise<Error> {
    let body: ProblemBody = {};
    try {
      body = (await response.json()) as ProblemBody;
    } catch {
      // not JSON; the status is all we have
    }
    const message = body.detail ?? body.title ?? `HTTP ${response.status}`;
    if (response.status === 400) return new ApiValidationError(message, body.errors ?? {});
    if (response.status === 503) return new ApiUnavailableError(message, body.code ?? 'unavailable');
    return new ApiHttpError(message, response.status);
  }
}
