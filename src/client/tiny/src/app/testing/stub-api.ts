import { HttpErrorResponse } from '@angular/common/http';
import { Observable, Subject, of, throwError } from 'rxjs';
import { ApiService } from '../api/api.service';
import {
  BackwardRequest,
  BackwardResponse,
  ExperimentResponse,
  ForwardResponse,
  GenerateRequest,
  NudgeResult,
  GenerateEvent,
  Modification,
} from '../api/models';
import { BACKWARD, EXPERIMENT, FORWARD, MODEL, NUDGE, WEIGHTS } from './fixtures';

/** Replaces ApiService in component tests. */
export class StubApi implements Partial<ApiService> {
  forwardError: string | null = null;
  generateSteps: string[] = ['x', 'y'];
  generateRequests: GenerateRequest[] = [];
  generateError: Error | null = null;
  /** How the stub ends a stream: with a completed event, an error event, or just stops (early end). */
  generateEnd: 'completed' | 'error' | 'none' = 'completed';
  /** The prompt the stub reports contexts for; set by tests that need shifted windows. */
  generateContextStarts: number[] | null = null;
  /** When set, generate waits for it between steps, so a test can cancel mid-stream. */
  gate: Promise<void> | null = null;

  getModel() {
    return of(MODEL);
  }

  getWeights() {
    return of(WEIGHTS);
  }

  forward(text: string): Observable<ForwardResponse> {
    void text;
    if (this.forwardError) {
      return throwError(
        () => new HttpErrorResponse({ status: 400, error: { errors: { text: [this.forwardError] } } }),
      );
    }
    return of(FORWARD);
  }

  backwardRequests: BackwardRequest[] = [];
  /** A 400 message for the text, or an HTTP status for any other failure. */
  backwardError: string | number | null = null;
  /** When set, requests wait on these subjects (one per call) so a test can answer them in any order. */
  backwardGate: Subject<BackwardResponse>[] | null = null;
  /** Fields of the nudge comparison to replace in the answer. */
  nudgeOverride: Partial<NudgeResult> = {};

  backward(request: BackwardRequest): Observable<BackwardResponse> {
    this.backwardRequests.push(request);
    if (typeof this.backwardError === 'string') {
      return throwError(
        () => new HttpErrorResponse({ status: 400, error: { errors: { text: [this.backwardError] } } }),
      );
    }
    if (typeof this.backwardError === 'number') {
      return throwError(() => new HttpErrorResponse({ status: this.backwardError as number }));
    }
    if (this.backwardGate) {
      const subject = new Subject<BackwardResponse>();
      this.backwardGate.push(subject);
      return subject;
    }
    return of(request.nudge ? { ...BACKWARD, nudge: { ...NUDGE, step: request.nudge.step ?? NUDGE.step, ...this.nudgeOverride } } : BACKWARD);
  }

  experimentRequests: { text: string; modifications: readonly Modification[] }[] = [];
  experimentError: string | null = null;

  experiment(text: string, modifications: readonly Modification[]): Observable<ExperimentResponse> {
    this.experimentRequests.push({ text, modifications });
    if (this.experimentError) {
      return throwError(
        () =>
          new HttpErrorResponse({
            status: 400,
            error: { errors: { 'modifications[0].head': [this.experimentError] } },
          }),
      );
    }
    return of(EXPERIMENT);
  }

  async *generate(request: GenerateRequest, signal?: AbortSignal): AsyncGenerator<GenerateEvent> {
    this.generateRequests.push(request);
    if (this.generateError) throw this.generateError;
    yield { type: 'started', streamVersion: 2, totalSteps: request.steps ?? this.generateSteps.length, contextLength: 4 };
    for (const [i, text] of this.generateSteps.entries()) {
      if (i === 1 && this.gate) await this.gate;
      if (signal?.aborted) throw new DOMException('Aborted', 'AbortError');
      yield { type: 'step', step: i, token: i, text, probabilities: [], contextStart: this.generateContextStarts?.[i] ?? 0 };
    }
    if (this.generateEnd === 'completed') {
      yield { type: 'completed', generatedSteps: this.generateSteps.length, finishReason: 'steps' };
    } else if (this.generateEnd === 'error') {
      yield { type: 'error', code: 'generation_failed', message: 'Generation failed. Try again.' };
    }
  }
}
