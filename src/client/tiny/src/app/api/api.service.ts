import { HttpClient, HttpErrorResponse } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { Observable } from 'rxjs';
import {
  BackwardRequest,
  BackwardResponse,
  ExperimentResponse,
  ForwardResponse,
  GenerateEvent,
  GenerateRequest,
  Modification,
  ModelInfo,
  WeightsResponse,
} from './models';
import { GenerationStreamError, checkedGenerateEvents } from './generation-events';
import { readNdjson } from './ndjson';

export class ApiError extends Error {}

/** A rejected request with every field message the server sent, keyed by field name (for example modifications[1].head). */
export class ValidationError extends Error {
  constructor(
    readonly title: string,
    readonly errors: Readonly<Record<string, readonly string[]>>,
  ) {
    super(Object.values(errors).flat()[0] ?? title);
  }
}

/** The field errors of a ProblemDetails body, or null when it has none. */
export function problemErrors(body: unknown): ValidationError | null {
  if (typeof body !== 'object' || body === null) return null;
  const { errors, title } = body as { errors?: unknown; title?: unknown };
  if (typeof errors !== 'object' || errors === null) return null;
  const clean: Record<string, string[]> = {};
  for (const [field, messages] of Object.entries(errors)) {
    const list = (Array.isArray(messages) ? messages : [messages]).filter((m): m is string => typeof m === 'string');
    if (list.length > 0) clean[field] = list;
  }
  return Object.keys(clean).length > 0
    ? new ValidationError(typeof title === 'string' ? title : 'Invalid request', clean)
    : null;
}

/** The field errors of a rejected HTTP request, or null for any other failure. */
export function validationErrors(e: unknown): ValidationError | null {
  if (e instanceof ValidationError) return e;
  return e instanceof HttpErrorResponse && e.status === 400 ? problemErrors(e.error) : null;
}

/** Picks a readable message out of an ASP.NET ProblemDetails body, or falls back. */
export function problemMessage(body: unknown, fallback: string): string {
  if (typeof body === 'object' && body !== null) {
    const { errors, detail, title } = body as {
      errors?: Record<string, string[]>;
      detail?: string;
      title?: string;
    };
    const first = errors ? Object.values(errors).flat()[0] : undefined;
    return first ?? detail ?? title ?? fallback;
  }
  return fallback;
}

export function errorMessage(e: unknown): string {
  if (e instanceof HttpErrorResponse) {
    if (e.status === 0) {
      return 'The API is not reachable. Start it with: dotnet run --project src/llm/tiny/Llm.Api';
    }
    return problemMessage(e.error, `Request failed (${e.status}).`);
  }
  return e instanceof Error ? e.message : 'Unexpected error.';
}

@Injectable({ providedIn: 'root' })
export class ApiService {
  private readonly http = inject(HttpClient);

  getModel(): Observable<ModelInfo> {
    return this.http.get<ModelInfo>('/api/model');
  }

  getWeights(): Observable<WeightsResponse> {
    return this.http.get<WeightsResponse>('/api/weights');
  }

  forward(text: string): Observable<ForwardResponse> {
    return this.http.post<ForwardResponse>('/api/forward', { text });
  }

  /** Runs the text on the model and on a temporary modified copy. The server's model is not changed. */
  experiment(text: string, modifications: readonly Modification[]): Observable<ExperimentResponse> {
    return this.http.post<ExperimentResponse>('/api/experiment', { text, modifications });
  }

  /** Loss and gradients of one training window, and optionally a one-weight nudge check. The server's model is not changed. */
  backward(request: BackwardRequest): Observable<BackwardResponse> {
    return this.http.post<BackwardResponse>('/api/backward', request);
  }

  /**
   * Streams generation events (stream version 2) as they arrive: started, steps, then one completed or error event.
   * It throws a GenerationStreamError if the stream breaks the protocol or ends without a terminal event.
   * Aborting the signal cancels the request.
   */
  async *generate(request: GenerateRequest, signal?: AbortSignal): AsyncGenerator<GenerateEvent> {
    const response = await fetch('/api/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Accept: 'application/x-ndjson' },
      body: JSON.stringify({ ...request, streamVersion: 2 }),
      signal,
    });
    if (!response.ok || !response.body) {
      let body: unknown = null;
      try {
        body = await response.json();
      } catch {
        // not JSON; use the fallback message
      }
      throw (
        (response.status === 400 ? problemErrors(body) : null) ??
        new ApiError(problemMessage(body, `Request failed (${response.status}).`))
      );
    }
    yield* checkedGenerateEvents(this.records(response.body), request.steps);
  }

  /** Decoded records. A line that is not JSON ends the stream with a readable error. */
  private async *records(body: ReadableStream<Uint8Array>): AsyncGenerator<unknown> {
    try {
      yield* readNdjson<unknown>(body);
    } catch (e) {
      if (e instanceof SyntaxError) throw new GenerationStreamError('The server sent a record that is not valid JSON.');
      throw e;
    }
  }
}
