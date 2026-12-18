import { Injectable } from '@angular/core';
import { Observable } from 'rxjs';
import { LiveTrainingEvent, TrainRequest, TrainingStreamItem } from './models';
import { ValidationError, problemErrors } from './api.service';

const NOT_REACHABLE =
  'The training service is not reachable. Start the API with: dotnet run --project src/llm/tiny/Llm.Api';

/** Removes the wrapper text SignalR puts around the message the server threw. */
function unwrap(e: unknown): string {
  const text = e instanceof Error ? e.message : typeof e === 'string' ? e : '';
  return text
    .replace(/^An (?:unexpected )?error occurred invoking '\w+' on the server\.\s*/, '')
    .replace(/^HubException:\s*/, '')
    .trim();
}

/**
 * The structured validation failure of a hub error, or null. Only the server's versioned envelope
 * (`{"kind":"validation","version":1,"errors":{...}}`) is parsed; field names are never guessed from message wording.
 */
export function hubValidation(e: unknown): ValidationError | null {
  const text = unwrap(e);
  if (!text.startsWith('{')) return null;
  try {
    const body = JSON.parse(text) as { kind?: unknown; version?: unknown; title?: unknown; errors?: unknown };
    if (body.kind !== 'validation' || body.version !== 1) return null;
    return problemErrors({ errors: body.errors, title: body.title });
  } catch {
    return null;
  }
}

/** Turns a SignalR error into the server's own message (the hub wraps it in a generic prefix). */
export function hubMessage(e: unknown): string {
  const structured = hubValidation(e);
  if (structured) return structured.message;
  return unwrap(e) || 'Training failed.';
}

/**
 * Starts a training run on the server and streams its events. Subscribing opens a hub connection, unsubscribing (or the end of
 * the stream) closes it. An idle page makes no connection. Components depend on this class, so tests can replace it.
 */
@Injectable({ providedIn: 'root', useFactory: () => new HubTrainingService() })
export abstract class TrainingService {
  abstract run(request: TrainRequest): Observable<TrainingStreamItem>;
}

export class HubTrainingService extends TrainingService {
  run(request: TrainRequest): Observable<TrainingStreamItem> {
    return new Observable<TrainingStreamItem>((subscriber) => {
      let closed = false;
      let connection: { stop(): Promise<void> } | null = null;
      let subscription: { dispose(): void } | null = null;

      void (async () => {
        try {
          // Loaded on first use, so the SignalR client is its own chunk and not part of the initial bundle.
          const signalr = await import('@microsoft/signalr');
          if (closed) return;
          subscriber.next({ type: 'connecting' });
          const hub = new signalr.HubConnectionBuilder().withUrl('/hubs/training').build();
          connection = hub;
          try {
            await hub.start();
          } catch {
            if (!closed) subscriber.error(new Error(NOT_REACHABLE));
            return;
          }
          if (closed) {
            await hub.stop();
            return;
          }
          subscriber.next({ type: 'connected' });
          subscription = hub.stream<LiveTrainingEvent>('TrainLive', request).subscribe({
            next: (event) => subscriber.next(event),
            error: (e) => subscriber.error(hubValidation(e) ?? new Error(missingMethod(e) ?? hubMessage(e))),
            complete: () => subscriber.complete(),
          });
        } catch (e) {
          if (!closed) subscriber.error(hubValidation(e) ?? new Error(hubMessage(e)));
        }
      })();

      return () => {
        closed = true;
        subscription?.dispose();
        void connection?.stop();
      };
    });
  }
}

/** An older server has no `TrainLive`: say so instead of showing the raw hub text. */
export function missingMethod(e: unknown): string | null {
  const text = e instanceof Error ? e.message : '';
  return /does not exist|method not found/i.test(text)
    ? 'The server does not support live training reports (TrainLive). Update and restart the API.'
    : null;
}
