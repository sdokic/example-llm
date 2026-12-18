import { HttpErrorResponse } from '@angular/common/http';
import { TestBed } from '@angular/core/testing';
import { Observable, Subject } from 'rxjs';
import { ApiService } from '../api/api.service';
import { ExperimentResponse, ForwardResponse } from '../api/models';
import { EXPERIMENT, FORWARD } from '../testing/fixtures';
import { StubApi } from '../testing/stub-api';
import { DEBOUNCE_MS, ModelStore } from './model.store';

interface Call<T> {
  text: string;
  subject: Subject<T>;
  /** True once the caller gave up on the request (an HTTP request would be aborted). */
  aborted: boolean;
  finished?: boolean;
}

function pending<T>(text: string, calls: Call<T>[]): Observable<T> {
  const call: Call<T> = { text, subject: new Subject<T>(), aborted: false };
  calls.push(call);
  return new Observable<T>((subscriber) => {
    const sub = call.subject.subscribe({
      next: (v) => {
        call.finished = true;
        subscriber.next(v);
      },
      error: (e) => {
        call.finished = true;
        subscriber.error(e);
      },
      complete: () => subscriber.complete(),
    });
    return () => {
      if (!call.finished) call.aborted = true;
      sub.unsubscribe();
    };
  });
}

/** Case 011: predictions and experiments follow the latest input. */
describe('ModelStore while typing', () => {
  let api: StubApi;
  let store: ModelStore;
  let forwards: Call<ForwardResponse>[];
  let experiments: Call<ExperimentResponse>[];

  const fwd = (tag: number): ForwardResponse => ({ ...FORWARD, tokens: [...FORWARD.tokens, tag] });
  const exp = (): ExperimentResponse => ({ ...EXPERIMENT });
  const server500 = () => new HttpErrorResponse({ status: 500 });

  /** Lets resolved promises run, so awaiting code in the store continues. */
  async function flush(): Promise<void> {
    for (let i = 0; i < 10; i++) await Promise.resolve();
  }

  function succeed<T>(call: Call<T>, value: T): void {
    call.subject.next(value);
    call.subject.complete();
  }

  beforeEach(async () => {
    api = new StubApi();
    TestBed.configureTestingModule({ providers: [{ provide: ApiService, useValue: api }] });
    store = TestBed.inject(ModelStore);
    await store.load();
    forwards = [];
    experiments = [];
    spyOn(api, 'forward').and.callFake((text: string) => pending(text, forwards));
    spyOn(api, 'experiment').and.callFake((text: string) => pending(text, experiments));
    jasmine.clock().install();
  });

  afterEach(() => jasmine.clock().uninstall());

  it('shows the text at once and sends one request for the final text after a pause', () => {
    void store.setText('a');
    void store.setText('ab');
    void store.setText('abc');
    expect(store.text()).toBe('abc');
    expect(store.forwardUpdating()).toBeTrue();
    jasmine.clock().tick(DEBOUNCE_MS - 1);
    expect(forwards.length).toBe(0);
    jasmine.clock().tick(1);
    expect(forwards.map((f) => f.text)).toEqual(['abc']);
  });

  it('keeps the old result, marked as updating, until the new result arrives', async () => {
    const before = store.forward();
    void store.setText('x');
    expect(store.forward()).toBe(before);
    expect(store.forwardUpdating()).toBeTrue();
    jasmine.clock().tick(DEBOUNCE_MS);
    const next = fwd(9);
    succeed(forwards[0], next);
    await flush();
    expect(store.forward()).toBe(next);
    expect(store.forwardUpdating()).toBeFalse();
  });

  it('ignores a slow response or failure from a request that a newer edit replaced', async () => {
    void store.setText('a');
    jasmine.clock().tick(DEBOUNCE_MS);
    void store.setText('ab');
    jasmine.clock().tick(DEBOUNCE_MS);
    expect(forwards.length).toBe(2);
    expect(forwards[0].aborted).toBeTrue();
    const newer = fwd(2);
    succeed(forwards[1], newer);
    await flush();
    forwards[0].subject.next(fwd(1)); // late
    forwards[0].subject.error(server500()); // late failure
    await flush();
    expect(store.forward()).toBe(newer);
    expect(store.forwardError()).toBeNull();
    expect(store.forwardUpdating()).toBeFalse();
  });

  it('a superseded failure cannot end the loading state of the latest request', async () => {
    void store.setText('a');
    jasmine.clock().tick(DEBOUNCE_MS);
    void store.setText('ab');
    jasmine.clock().tick(DEBOUNCE_MS);
    forwards[0].subject.error(server500());
    await flush();
    expect(store.forwardError()).toBeNull();
    expect(store.forwardUpdating()).toBeTrue(); // still waiting for "ab"
  });

  it('cancels a pending experiment as soon as the text is edited, even during the debounce', async () => {
    const run = store.addModification({ kind: 'ablateHead', head: 0 });
    expect(experiments.length).toBe(1);
    void store.setText('ab');
    expect(experiments[0].aborted).toBeTrue();
    await run; // settles because it was cancelled
    experiments[0].subject.next(exp()); // late
    await flush();
    expect(store.experiment()).toBeNull();
    expect(store.experimentUpdating()).toBeTrue(); // waits for the new forward result
  });

  it('runs the experiment after the forward result for the current text, with the latest modifications', async () => {
    void store.setText('ab');
    jasmine.clock().tick(DEBOUNCE_MS);
    void store.addModification({ kind: 'ablateHead', head: 0 });
    void store.addModification({ kind: 'ablateHead', head: 1 });
    expect(experiments.length).toBe(0); // the forward result for "ab" is not here yet
    expect(store.experimentUpdating()).toBeTrue();
    succeed(forwards[0], fwd(2));
    await flush();
    expect(experiments.length).toBe(1);
    expect(experiments[0].text).toBe('ab');
    const result = exp();
    succeed(experiments[0], result);
    await flush();
    expect(store.experiment()).toBe(result);
    expect(store.experimentUpdating()).toBeFalse();
  });

  it('replaces the experiment request when the modifications change and ignores the old response', async () => {
    void store.addModification({ kind: 'ablateHead', head: 0 });
    void store.addModification({ kind: 'ablateHead', head: 1 });
    expect(experiments.length).toBe(2);
    expect(experiments[0].aborted).toBeTrue();
    const newer = exp();
    succeed(experiments[1], newer);
    await flush();
    experiments[0].subject.next(exp()); // late
    await flush();
    expect(store.experiment()).toBe(newer);
  });

  it('keeps the forward and experiment updating states independent', async () => {
    void store.addModification({ kind: 'ablateHead', head: 0 });
    expect(store.experimentUpdating()).toBeTrue();
    expect(store.forwardUpdating()).toBeFalse();
    succeed(experiments[0], exp());
    await flush();
    expect(store.experimentUpdating()).toBeFalse();
    void store.setText('ab');
    expect(store.forwardUpdating()).toBeTrue();
    expect(store.experimentUpdating()).toBeTrue();
    jasmine.clock().tick(DEBOUNCE_MS);
    succeed(forwards[0], fwd(2));
    await flush();
    expect(store.forwardUpdating()).toBeFalse();
    expect(store.experimentUpdating()).toBeTrue(); // its own result has not arrived
    succeed(experiments[1], exp());
    await flush();
    expect(store.experimentUpdating()).toBeFalse();
  });

  it('clearing the text cancels timers and requests, clears results and errors and keeps modifications', async () => {
    void store.addModification({ kind: 'ablateHead', head: 0 });
    succeed(experiments[0], exp());
    await flush();
    void store.setText('ab');
    jasmine.clock().tick(DEBOUNCE_MS);
    const calls = forwards.length;
    void store.setText('');
    jasmine.clock().tick(DEBOUNCE_MS * 5);
    forwards[0].subject.next(fwd(1)); // late
    await flush();
    expect(forwards.length).toBe(calls);
    expect(forwards[0].aborted).toBeTrue();
    expect(store.forward()).toBeNull();
    expect(store.forwardError()).toBeNull();
    expect(store.experiment()).toBeNull();
    expect(store.forwardUpdating()).toBeFalse();
    expect(store.experimentUpdating()).toBeFalse();
    expect(store.modifications().length).toBe(1);

    // The next nonempty prompt uses the modification that was kept.
    void store.setText('cd');
    jasmine.clock().tick(DEBOUNCE_MS);
    succeed(forwards.at(-1)!, fwd(3));
    await flush();
    expect(experiments.at(-1)!.text).toBe('cd');
  });

  it('clearing the text during the debounce sends no request', () => {
    void store.setText('ab');
    void store.setText('');
    jasmine.clock().tick(DEBOUNCE_MS * 5);
    expect(forwards.length).toBe(0);
    expect(store.forwardUpdating()).toBeFalse();
  });

  it('shows no error for a cancelled request', async () => {
    void store.setText('a');
    jasmine.clock().tick(DEBOUNCE_MS);
    void store.setText('ab');
    await flush();
    expect(store.forwardError()).toBeNull();
  });

  it('shows a retryable failure and retries now with the latest input', async () => {
    void store.setText('ab');
    jasmine.clock().tick(DEBOUNCE_MS);
    forwards[0].subject.error(server500());
    await flush();
    expect(store.forwardError()).not.toBeNull();
    expect(store.forwardRetryable()).toBeTrue();
    expect(store.forwardUpdating()).toBeFalse();
    void store.retryForward(); // an explicit retry does not wait
    expect(forwards.length).toBe(2);
    expect(forwards[1].text).toBe('ab');
    const ok = fwd(5);
    succeed(forwards[1], ok);
    await flush();
    expect(store.forwardError()).toBeNull();
    expect(store.forward()).toBe(ok);
  });

  it('does not offer retry for a rejected input', async () => {
    void store.setText('X');
    jasmine.clock().tick(DEBOUNCE_MS);
    forwards[0].subject.error(new HttpErrorResponse({ status: 400, error: { errors: { text: ['bad'] } } }));
    await flush();
    expect(store.forwardError()).toBe('bad');
    expect(store.forwardRetryable()).toBeFalse();
  });

  it('retries a failed experiment with the latest modifications', async () => {
    void store.addModification({ kind: 'ablateHead', head: 0 });
    experiments[0].subject.error(server500());
    await flush();
    expect(store.experimentError()).not.toBeNull();
    expect(store.experimentRetryable()).toBeTrue();
    void store.retryExperiment();
    expect(experiments.length).toBe(2);
    const result = exp();
    succeed(experiments[1], result);
    await flush();
    expect(store.experiment()).toBe(result);
    expect(store.experimentError()).toBeNull();
  });

  it('announces when a request starts and completes, not for every keystroke', async () => {
    const seen = [store.announcement()];
    const record = () => {
      if (seen.at(-1) !== store.announcement()) seen.push(store.announcement());
    };
    for (const t of ['a', 'ab', 'abc']) {
      void store.setText(t);
      record();
    }
    jasmine.clock().tick(DEBOUNCE_MS);
    record();
    succeed(forwards[0], fwd(3));
    await flush();
    record();
    expect(seen).toEqual(['Predictions updated.', 'Updating predictions.', 'Predictions updated.']);
  });
});
