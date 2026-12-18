import { fakeAsync, TestBed, tick } from '@angular/core/testing';
import { ApiService } from '../api/api.service';
import { BackwardResponse } from '../api/models';
import { BACKWARD } from '../testing/fixtures';
import { StubApi } from '../testing/stub-api';
import { DEBOUNCE_MS, ModelStore } from '../state/model.store';
import { BACKPROP_INITIAL_TEXT, BackpropStore, stepProblem } from './backprop.store';

describe('BackpropStore', () => {
  let api: StubApi;
  let store: BackpropStore;

  beforeEach(async () => {
    api = new StubApi();
    TestBed.configureTestingModule({ providers: [{ provide: ApiService, useValue: api }] });
    await TestBed.inject(ModelStore).load();
    store = TestBed.inject(BackpropStore);
  });

  it('starts with the default window and the server default step', async () => {
    store.ensureStarted();
    await Promise.resolve();
    expect(store.text()).toBe(BACKPROP_INITIAL_TEXT);
    expect(store.step()).toBe(-0.001);
    expect(api.backwardRequests).toEqual([{ text: BACKPROP_INITIAL_TEXT }]);
    expect(store.result()?.meanLoss).toBe(BACKWARD.meanLoss);
    expect(store.current()).toBeTrue();
  });

  it('starts only once', () => {
    store.ensureStarted();
    store.ensureStarted();
    expect(api.backwardRequests.length).toBe(1);
  });

  it('puts all parameter gradients in one flat array with offsets by name', async () => {
    await store.setText('ab ', true);
    const flat = store.flatGradients()!;
    expect(flat.values.length).toBe(10);
    expect(flat.tensors.map((t) => [t.name, t.offset])).toEqual([['tok_emb', 0], ['ln_f.gain', 8]]);
  });

  it('waits for a typing pause and sends only the last text', fakeAsync(() => {
    store.ensureStarted();
    api.backwardRequests.length = 0;
    void store.setText('ab');
    tick(DEBOUNCE_MS - 1);
    void store.setText('abc');
    tick(DEBOUNCE_MS - 1);
    expect(api.backwardRequests.length).toBe(0);
    tick(1);
    expect(api.backwardRequests).toEqual([{ text: 'abc' }]);
  }));

  it('cancels a superseded request and ignores its late answer', async () => {
    api.backwardGate = [];
    const first = store.setText('ab', true);
    const second = store.setText('abc', true);
    const [one, two] = api.backwardGate;
    expect(one.observed).toBeFalse(); // unsubscribed, which aborts the HTTP request
    two.next({ ...BACKWARD, meanLoss: 2 });
    await Promise.all([first, second]);
    one.next({ ...BACKWARD, meanLoss: 9 });
    expect(store.result()?.meanLoss).toBe(2);
    expect(store.resultText()).toBe('abc');
  });

  it('shows the empty and too-short states without asking the API', async () => {
    await store.setText('');
    expect(store.status()).toBe('empty');
    await store.setText('a');
    expect(store.status()).toBe('too-short');
    expect(store.result()).toBeNull();
    await store.setText('ab');
    expect(store.status()).toBe('ready');
    expect(api.backwardRequests.length).toBe(1);
  });

  it('keeps the server message for a rejected window and offers no retry', async () => {
    api.backwardError = 'Character X is not in the vocabulary.';
    await store.setText('abX', true);
    expect(store.error()).toBe('Character X is not in the vocabulary.');
    expect(store.retryable()).toBeFalse();
    expect(store.result()).toBeNull();
  });

  it('offers retry after another failure, and recovers', async () => {
    api.backwardError = 500;
    await store.setText('ab ', true);
    expect(store.error()).toContain('Request failed');
    expect(store.retryable()).toBeTrue();
    api.backwardError = null;
    await store.retry();
    expect(store.error()).toBeNull();
    expect(store.result()).not.toBeNull();
  });

  it('marks the result outdated while an edit is pending', fakeAsync(() => {
    store.ensureStarted();
    tick(0);
    void store.setText('ab');
    expect(store.updating()).toBeTrue();
    expect(store.current()).toBeFalse();
    tick(DEBOUNCE_MS);
    expect(store.current()).toBeTrue();
  }));

  describe('nudge', () => {
    beforeEach(async () => {
      await store.setText('ab ', true);
      store.select({ tensor: 'tok_emb', index: 1 });
      store.setStep(-0.001);
    });

    it('sends the window, the selected value and the step, and keeps only the comparison', async () => {
      const before = store.result();
      await store.runNudge();
      expect(api.backwardRequests.at(-1)).toEqual({ text: 'ab ', nudge: { tensor: 'tok_emb', index: 1, step: -0.001 } });
      expect(store.nudge()?.predictedChange).toBe(0.0002);
      expect(store.result()).toBe(before);
    });

    it('reads the gradient and old value of the selection', () => {
      expect(store.selectedGradient()).toBeCloseTo(-0.2, 6);
      expect(store.selectedWeight()).toBe(-0.2);
    });

    it('clears the comparison when the step, the selection or the text changes', async () => {
      await store.runNudge();
      store.setStep(-0.002);
      expect(store.nudge()).toBeNull();
      await store.runNudge();
      store.select({ tensor: 'tok_emb', index: 2 });
      expect(store.nudge()).toBeNull();
      await store.runNudge();
      await store.setText('ab', true);
      expect(store.nudge()).toBeNull();
    });

    it('ignores a late nudge answer after the step changed', async () => {
      api.backwardGate = [];
      const run = store.runNudge();
      store.setStep(-0.5);
      api.backwardGate[0].next({ ...BACKWARD, nudge: { ...BACKWARD.nudge!, tensor: 'late' } } as BackwardResponse);
      await run;
      expect(store.nudge()).toBeNull();
      expect(store.nudging()).toBeFalse();
    });

    it('does not run for a bad step, no selection or an outdated result', async () => {
      store.setStep(0);
      expect(store.canNudge()).toBeFalse();
      expect(store.stepError()).toContain('0');
      store.setStep(5);
      expect(store.canNudge()).toBeFalse();
      store.setStep(null);
      expect(store.canNudge()).toBeFalse();
      store.setStep(0.01);
      expect(store.canNudge()).toBeTrue();
      store.select(null);
      expect(store.canNudge()).toBeFalse();
      store.select({ tensor: 'tok_emb', index: 0 });
      void store.setText('ab');
      expect(store.canNudge()).toBeFalse();
    });

    it('shows a rejected nudge', async () => {
      await store.runNudge();
      api.backwardError = 'bad';
      store.setStep(0.002);
      await store.runNudge();
      expect(store.nudgeError()).toBe('bad');
      expect(store.nudge()).toBeNull();
    });
  });

  it('reads its limits from the server capabilities', () => {
    const limits = store.limits()!;
    expect(stepProblem(0, limits)).toContain('0');
    expect(stepProblem(1.5, limits)).toContain('between');
    expect(stepProblem(Number.NaN, limits)).not.toBeNull();
    expect(stepProblem(-1, limits)).toBeNull();
    expect(stepProblem(1, limits)).toBeNull();
  });
});
