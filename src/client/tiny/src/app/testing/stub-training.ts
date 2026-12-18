import { Observable, Subject } from 'rxjs';
import { TrainRequest, TrainingStreamItem } from '../api/models';
import { TrainingService } from '../api/training.service';

/** Replaces TrainingService in tests. A test pushes events with `emit` and counts the open streams with `open`. */
export class StubTraining extends TrainingService {
  requests: TrainRequest[] = [];
  /** Number of streams subscribed right now (the real service holds one hub connection per stream). */
  open = 0;
  /** Number of times a stream was subscribed. */
  subscriptions = 0;
  /** One emit function per subscription, oldest first, so a test can push into an earlier run's stream. */
  emitters: ((event: TrainingStreamItem) => void)[] = [];
  private subject: Subject<TrainingStreamItem> | null = null;

  run(request: TrainRequest): Observable<TrainingStreamItem> {
    this.requests.push(request);
    return new Observable<TrainingStreamItem>((subscriber) => {
      this.open++;
      this.subscriptions++;
      const subject = new Subject<TrainingStreamItem>();
      this.subject = subject;
      this.emitters.push((event) => subject.next(event));
      const inner = subject.subscribe(subscriber);
      return () => {
        this.open--;
        inner.unsubscribe();
      };
    });
  }

  emit(event: TrainingStreamItem): void {
    this.subject?.next(event);
  }

  fail(message: string): void {
    this.subject?.error(new Error(message));
  }

  failWith(error: Error): void {
    this.subject?.error(error);
  }

  end(): void {
    this.subject?.complete();
  }
}
