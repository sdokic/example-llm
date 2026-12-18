import { TestBed } from '@angular/core/testing';
import { ApiService } from '../api/api.service';
import { ModelStore } from '../state/model.store';
import { StubApi } from '../testing/stub-api';
import { LiveCompleted, LiveProgress, LiveSnapshot, LiveStarted } from '../api/models';
import { TrainingService } from '../api/training.service';
import { StubTraining } from '../testing/stub-training';
import { MAX_POINTS, MAX_SAMPLES, TICK_MS, TrainingStore } from './training.store';

export const STARTED: LiveStarted = {
  type: 'started',
  totalSteps: 100,
  parameterCount: 10,
  trainingSentences: 90,
  validationSentences: 10,
  uniformLoss: 3.3322,
  reportEvery: 50,
  snapshotMinSteps: 250,
  snapshotMinSeconds: 1,
};

export function progress(step: number, training = 3 - step / 100, elapsedMs = step * 10): LiveProgress {
  return {
    type: 'progress',
    step,
    elapsedMs,
    batchLoss: training,
    trainingLoss: training,
    validationLoss: training + 0.1,
  };
}

export function snapshot(step: number, sample = `sample ${step}`, elapsedMs = step * 10): LiveSnapshot {
  return {
    type: 'snapshot',
    step,
    elapsedMs,
    sample,
    final: false,
    tensors: [
      { name: 'tok_emb', shape: [2, 2], values: [step, 1, 2, 3] },
      { name: 'ln_f.gain', shape: [2], values: [1, 1] },
    ],
  };
}

export const COMPLETED: LiveCompleted = {
  type: 'completed',
  step: 100,
  elapsedMs: 4000,
  trainingLoss: 0.4,
  validationLoss: 0.5,
};

describe('TrainingStore', () => {
  let service: StubTraining;
  let store: TrainingStore;
  let now: number;

  beforeEach(async () => {
    service = new StubTraining();
    TestBed.configureTestingModule({
      providers: [
        TrainingStore,
        { provide: TrainingService, useValue: service },
        { provide: ApiService, useValue: new StubApi() },
      ],
    });
    await TestBed.inject(ModelStore).load();
    store = TestBed.inject(TrainingStore);
    now = 1000;
    store.clock.now = () => now;
  });

  it('retains the first step-0 loss pair separately from snapshots and chart retention', () => {
    store.start();
    service.emit(STARTED);
    service.emit(snapshot(0));
    expect(store.initialLosses()).toBeNull();
    service.emit(progress(0, 3));
    const initial = store.initialLosses();
    service.emit(progress(0, 99));
    for (let i = 1; i <= MAX_POINTS; i++) service.emit(progress(i, 2));
    expect(store.points()[0].step).toBeGreaterThan(0);
    expect(store.initialLosses()).toBe(initial);
    expect(initial).toEqual({ training: 3, validation: 3.1 });
  });

  it('does not use a later loss report or uniform reference as step-0 losses', () => {
    store.start();
    service.emit(STARTED);
    service.emit(progress(50, 2));
    expect(store.uniformLoss()).not.toBeNull();
    expect(store.initialLosses()).toBeNull();
  });

  it('clears loss baselines on reset/new runs, ignores stale reports and retains on stop/failure', () => {
    store.start();
    service.emit(STARTED);
    service.emit(progress(0, 3));
    const old = service.emitters[0];
    store.stop();
    expect(store.initialLosses()?.training).toBe(3);
    store.start();
    expect(store.initialLosses()).toBeNull();
    old(progress(0, 99));
    expect(store.initialLosses()).toBeNull();
    service.emit(STARTED);
    service.emit(progress(0, 5));
    service.fail('sample failure');
    expect(store.initialLosses()?.training).toBe(5);
    store.reset();
    expect(store.initialLosses()).toBeNull();
  });

  it('makes no connection until a run starts', () => {
    expect(service.subscriptions).toBe(0);
    expect(store.status()).toBe('idle');
  });

  it('sends the settings of the form and keeps the history of a full run', () => {
    store.seed.set(7);
    store.steps.set(100);
    store.learningRate.set(0.02);
    store.start();
    expect(service.requests).toEqual([{ seed: 7, steps: 100, learningRate: 0.02 }]);

    service.emit({ type: 'connected' });
    service.emit(STARTED);
    service.emit(progress(0));
    service.emit(snapshot(0));
    service.emit(progress(50));
    expect(store.step()).toBe(50);
    expect(store.totalSteps()).toBe(100);
    expect(store.uniformLoss()).toBe(3.3322);
    expect(store.points().map((p) => p.step)).toEqual([0, 50]);
    expect(store.latest()?.validation).toBeCloseTo(2.6, 5);
    expect(store.latestSample()?.text).toBe('sample 0');
    expect(store.flat()?.values.length).toBe(6);

    service.emit(snapshot(100));
    service.emit(progress(100, 0.4));
    service.emit(COMPLETED);
    expect(store.status()).toBe('completed');
    expect(store.finalLosses()).toEqual({ training: 0.4, validation: 0.5 });
    expect(service.open).toBe(0);
  });

  it('moves through connecting, waiting and training, and announces training only when the server started it', () => {
    store.start();
    expect(store.status()).toBe('connecting');
    expect(store.running()).toBeTrue();
    expect(store.announcement()).not.toContain('Training started');

    service.emit({ type: 'connecting' });
    service.emit({ type: 'connected' });
    expect(store.status()).toBe('waiting');
    expect(store.running()).toBeTrue();
    expect(store.announcement()).not.toContain('Training started');
    expect(store.ticking).toBeFalse();

    service.emit(STARTED);
    expect(store.status()).toBe('training');
    expect(store.announcement()).toBe('Training started.');
    expect(store.ticking).toBeTrue();
  });

  it('keeps the weights and the sample on a progress event and records the snapshot step separately', () => {
    store.start();
    service.emit(STARTED);
    service.emit(snapshot(0));
    const tensors = store.tensors();
    const samples = store.samples();

    service.emit(progress(50));
    service.emit(progress(60));

    expect(store.step()).toBe(60);
    expect(store.snapshotStep()).toBe(0);
    expect(store.tensors()).toBe(tensors);
    expect(store.samples()).toBe(samples);

    service.emit(snapshot(50));
    expect(store.snapshotStep()).toBe(50);
    expect(store.step()).toBe(60);
    expect(store.tensors()).not.toBe(tensors);
    expect(store.samples().map((s) => s.step)).toEqual([0, 50]);
  });

  it('starts the training time at acceptance, reconciles with the server and never goes backwards', () => {
    store.start();
    now = 5000;
    service.emit({ type: 'connected' });
    now = 9000;
    expect(store.elapsedMs()).toBe(0);
    service.emit(STARTED);
    expect(store.elapsedMs()).toBe(0);

    now = 9700;
    store.tick();
    expect(store.elapsedMs()).toBe(700);

    service.emit(progress(50, 1, 1500));
    expect(store.elapsedMs()).toBe(1500);
    now = 10200;
    store.tick();
    expect(store.elapsedMs()).toBe(2000);

    // A server value below what the display already reached does not move it back.
    service.emit(progress(60, 1, 1800));
    expect(store.elapsedMs()).toBe(2000);
  });

  it('freezes the time on stop and failure, and takes the server value on completion', () => {
    store.start();
    service.emit(STARTED);
    now += 800;
    store.tick();
    store.stop();
    expect(store.elapsedMs()).toBe(800);
    expect(store.ticking).toBeFalse();
    now += 5000;
    store.tick();
    expect(store.elapsedMs()).toBe(800);

    store.start();
    service.emit(STARTED);
    now += 300;
    store.tick();
    service.fail('boom');
    expect(store.elapsedMs()).toBe(300);
    expect(store.ticking).toBeFalse();

    store.start();
    service.emit(STARTED);
    now += 100;
    store.tick();
    service.emit(COMPLETED);
    expect(store.elapsedMs()).toBe(4000);
    expect(store.ticking).toBeFalse();
  });

  it('leaves out settings that are empty so the server uses its defaults', () => {
    store.seed.set(null);
    store.steps.set(null);
    store.learningRate.set(null);
    store.start();
    expect(service.requests).toEqual([{}]);
  });

  it('stop ends the stream and keeps what is shown; events after it are ignored', () => {
    store.start();
    service.emit(STARTED);
    service.emit(progress(0));
    service.emit(snapshot(0));
    service.emit(progress(50));

    store.stop();

    expect(store.status()).toBe('stopped');
    expect(service.open).toBe(0);
    service.emit(progress(100));
    expect(store.points().length).toBe(2);
    expect(store.flat()).not.toBeNull();
    expect(store.announcement()).toContain('stopped at step 50');
  });

  it('can stop while connecting or waiting, before any training', () => {
    store.start();
    service.emit({ type: 'connected' });
    store.stop();
    expect(store.status()).toBe('stopped');
    expect(store.announcement()).toContain('before training started');
    expect(service.open).toBe(0);
  });

  it('reset clears the chart, the map and the samples', () => {
    store.start();
    service.emit(STARTED);
    service.emit(progress(0));
    service.emit(snapshot(0));
    service.emit(COMPLETED);

    store.reset();

    expect(store.status()).toBe('idle');
    expect(store.points()).toEqual([]);
    expect(store.samples()).toEqual([]);
    expect(store.flat()).toBeNull();
    expect(store.snapshotStep()).toBeNull();
    expect(store.finalLosses()).toBeNull();
    expect(store.elapsedMs()).toBe(0);
  });

  it('does not reset while a run is active, including while connecting', () => {
    store.start();
    store.reset();
    expect(store.status()).toBe('connecting');
    service.emit(STARTED);
    service.emit(progress(0));
    store.reset();
    expect(store.points().length).toBe(1);
    expect(store.status()).toBe('training');
  });

  it('shows the server message when the run fails, keeps the last results and can start again', () => {
    store.start();
    service.emit(STARTED);
    service.emit(snapshot(0));
    service.fail('steps must be a whole number from 1 to 20000.');
    expect(store.status()).toBe('failed');
    expect(store.error()).toBe('steps must be a whole number from 1 to 20000.');
    expect(store.flat()).not.toBeNull();
    expect(service.open).toBe(0);

    store.start();
    expect(store.status()).toBe('connecting');
    expect(store.error()).toBeNull();
    expect(service.subscriptions).toBe(2);
  });

  it('treats a stream that ends before completion as a failure, in any active phase', () => {
    store.start();
    service.emit(STARTED);
    service.end();
    expect(store.status()).toBe('failed');
    expect(store.error()).toContain('closed');

    store.start();
    service.emit({ type: 'connected' });
    service.end();
    expect(store.status()).toBe('failed');
  });

  it('starts again after a completion or a stop, with a clean history', () => {
    store.start();
    service.emit(progress(0));
    service.emit(COMPLETED);
    store.start();
    expect(store.points()).toEqual([]);
    expect(store.status()).toBe('connecting');
    store.stop();
    store.start();
    expect(store.status()).toBe('connecting');
    expect(service.subscriptions).toBe(3);
    expect(service.open).toBe(1);
  });

  it('ignores events of an earlier run', () => {
    store.start();
    service.emit(STARTED);
    store.stop();
    const first = service.emitters.at(-1)!;
    store.start();
    service.emit({ type: 'connected' });

    first(progress(70));
    first(snapshot(70));

    expect(store.points()).toEqual([]);
    expect(store.snapshotStep()).toBeNull();
    expect(store.status()).toBe('waiting');
  });

  it('ignores a second start while running', () => {
    store.start();
    store.start();
    expect(service.subscriptions).toBe(1);
  });

  it('keeps only the newest samples', () => {
    store.start();
    for (let i = 0; i < MAX_SAMPLES + 5; i++) service.emit(snapshot(i));
    expect(store.samples().length).toBe(MAX_SAMPLES);
    expect(store.samples()[0].step).toBe(5);
    expect(store.latestSample()?.step).toBe(MAX_SAMPLES + 4);
  });

  it('closes the stream and the timer when it is destroyed', () => {
    store.start();
    service.emit(STARTED);
    expect(service.open).toBe(1);
    expect(store.ticking).toBeTrue();
    TestBed.resetTestingModule();
    expect(service.open).toBe(0);
    expect(store.ticking).toBeFalse();
  });

  it('advances the elapsed time from a real timer while training', () => {
    jasmine.clock().install();
    try {
      store.start();
      service.emit(STARTED);
      now += 1000;
      jasmine.clock().tick(TICK_MS);
      expect(store.elapsedMs()).toBe(1000);
      store.stop();
      jasmine.clock().tick(TICK_MS * 4);
      now += 9999;
      expect(store.elapsedMs()).toBe(1000);
    } finally {
      jasmine.clock().uninstall();
    }
  });

  it('announces lifecycle changes but not each progress event or clock tick', () => {
    store.start();
    service.emit(STARTED);
    const started = store.announcement();
    service.emit(progress(0));
    service.emit(snapshot(0));
    service.emit(progress(50));
    now += 1000;
    store.tick();
    expect(store.announcement()).toBe(started);
    service.emit(COMPLETED);
    expect(store.announcement()).toContain('completed');
  });
  describe('baseline (case 020)', () => {
    it('keeps the step 0 snapshot as the baseline while the latest snapshot moves on', () => {
      store.start();
      service.emit(STARTED);
      expect(store.baseline()).toBeNull();
      service.emit(snapshot(0));
      service.emit(snapshot(300));
      expect(store.baseline()?.[0].values[0]).toBe(0);
      expect(store.tensors()?.[0].values[0]).toBe(300);
      expect(store.baselineFlat()?.values.length).toBe(6);
    });

    it('does not take a first snapshot that is not step 0 as the start', () => {
      store.start();
      service.emit(STARTED);
      service.emit(snapshot(300));
      expect(store.baseline()).toBeNull();
    });

    it('clears on reset and gives a new run its own baseline', () => {
      store.start();
      service.emit(STARTED);
      service.emit(snapshot(0));
      service.emit(COMPLETED);
      store.reset();
      expect(store.baseline()).toBeNull();
      store.start();
      service.emit(STARTED);
      service.emit(snapshot(0));
      expect(store.baseline()).not.toBeNull();
    });

    it('ignores events of an older run', () => {
      store.start();
      const old = service.emitters[0];
      store.stop();
      store.reset();
      store.start();
      old(snapshot(0));
      expect(store.baseline()).toBeNull();
    });

    it('keeps the baseline and the last snapshot after a stop or a failure', () => {
      store.start();
      service.emit(STARTED);
      service.emit(snapshot(0));
      service.emit(snapshot(300));
      store.stop();
      expect(store.baseline()).not.toBeNull();
      expect(store.tensors()?.[0].values[0]).toBe(300);
      store.reset();
      store.start();
      service.emit(STARTED);
      service.emit(snapshot(0));
      service.fail('boom');
      expect(store.status()).toBe('failed');
      expect(store.baseline()).not.toBeNull();
    });
  });
});
