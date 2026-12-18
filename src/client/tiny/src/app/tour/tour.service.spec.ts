import { TestBed } from '@angular/core/testing';
import { ApiService } from '../api/api.service';
import { Modification } from '../api/models';
import { ModelStore } from '../state/model.store';
import { StubApi } from '../testing/stub-api';
import { TOUR_PROMPT, TOUR_STEPS } from './tour-steps';
import { TOUR_SEEN_KEY, TOUR_STORAGE, TourHost, TourService } from './tour.service';

class FakeStorage {
  items = new Map<string, string>();
  getItem(k: string) {
    return this.items.get(k) ?? null;
  }
  setItem(k: string, v: string) {
    this.items.set(k, v);
  }
}

const throwingStorage = {
  getItem: () => {
    throw new Error('blocked');
  },
  setItem: () => {
    throw new Error('blocked');
  },
};

describe('TourService', () => {
  let api: StubApi;
  let store: ModelStore;
  let tour: TourService;
  let storage: FakeStorage;
  let workspace: 'explore' | 'experiments' | 'training' | 'backprop';
  let host: TourHost;

  async function setup(stor: unknown = new FakeStorage()) {
    TestBed.resetTestingModule();
    api = new StubApi();
    storage = stor as FakeStorage;
    TestBed.configureTestingModule({
      providers: [
        { provide: ApiService, useValue: api },
        { provide: TOUR_STORAGE, useValue: stor },
      ],
    });
    store = TestBed.inject(ModelStore);
    tour = TestBed.inject(TourService);
    workspace = 'experiments';
    host = { workspace: () => workspace, setWorkspace: (w) => (workspace = w) };
    tour.attach(host);
    await store.load();
    await store.setText('ab.', true);
  }

  beforeEach(() => setup());

  it('starts on the tour prompt and restores the whole view when skipped', async () => {
    const mod: Modification = { kind: 'ablateHead', head: 0 };
    await store.addModification(mod);
    store.selectStage(3);
    store.selectPosition(0);
    api.experimentRequests.length = 0;

    await tour.start(null);
    expect(tour.active()).toBeTrue();
    expect(store.text()).toBe(TOUR_PROMPT);
    expect(workspace).toBe('explore');
    expect(store.modifications()).toEqual([]);

    await tour.close('skipped');
    expect(tour.active()).toBeFalse();
    expect(store.text()).toBe('ab.');
    expect(store.position()).toBe(0);
    expect(store.stageIndex()).toBe(3);
    expect(workspace).toBe('experiments');
    expect(store.modifications()).toEqual([mod]);
    // The only experiment request is the restore of the user's own text and change.
    expect(api.experimentRequests.map((r) => r.text)).toEqual(['ab.']);
  });

  it('restores open panels, scroll and focus', async () => {
    const details = document.createElement('details');
    details.dataset['tourPanel'] = 'attention';
    const opener = document.createElement('button');
    document.body.append(details, opener);
    try {
      await tour.start(opener);
      await tour.goTo(TOUR_STEPS.findIndex((s) => s.panel === 'attention'));
      expect(details.open).toBeTrue();
      await tour.close('finished');
      expect(details.open).toBeFalse();
      expect(document.activeElement).toBe(opener);
    } finally {
      details.remove();
      opener.remove();
    }
  });

  it('moves with next, back and goTo within bounds', async () => {
    await tour.start(null);
    await tour.back();
    expect(tour.stepIndex()).toBe(0);
    await tour.next();
    expect(tour.stepIndex()).toBe(1);
    await tour.goTo(TOUR_STEPS.length - 1);
    await tour.next();
    expect(tour.stepIndex()).toBe(TOUR_STEPS.length - 1);
    await tour.goTo(99);
    expect(tour.stepIndex()).toBe(TOUR_STEPS.length - 1);
    expect(tour.stepText()).toContain('parameters');
  });

  it('selects the pipeline stage a step names', async () => {
    await tour.start(null);
    await tour.goTo(TOUR_STEPS.findIndex((s) => s.id === 'ffn'));
    expect(store.stage().id).toBe('ffn');
  });

  it('ignores a second start while active', async () => {
    await tour.start(null);
    await tour.next();
    await tour.start(null);
    expect(tour.stepIndex()).toBe(1);
  });

  it('returns to the Backprop tab when the tour was opened from there', async () => {
    workspace = 'backprop';
    await tour.start(null);
    expect(workspace).toBe('explore');
    await tour.close('skipped');
    expect(workspace).toBe('backprop');
  });

  it('restores and reports when the trace cannot be loaded', async () => {
    api.forwardError = 'The server said no.';
    await tour.start(null);
    expect(tour.active()).toBeFalse();
    expect(tour.error()).toContain('cannot start');
    expect(tour.error()).toContain('The server said no.');
    expect(store.text()).toBe('ab.');
    expect(workspace).toBe('experiments');
    expect(storage.getItem(TOUR_SEEN_KEY)).toBeNull();
    tour.dismiss();
    expect(tour.error()).toBeNull();
  });

  it('says so when the target of a step is not on the page, and still shows the step', async () => {
    await tour.start(null); // this spec has no screen, so no anchor exists
    expect(tour.targetMissing()).toBeTrue();
    expect(tour.stepText()).toContain('single characters');
    await tour.goTo(TOUR_STEPS.length - 1); // the closing step has no target
    expect(tour.targetMissing()).toBeFalse();
  });

  it('does not start without a loaded model', async () => {
    store.model.set(null);
    await tour.start(null);
    expect(tour.active()).toBeFalse();
    expect(tour.error()).toContain('not loaded');
  });

  it('ends when the user edits the prompt during the tour', async () => {
    await tour.start(null);
    await store.setText('x', true);
    TestBed.tick(); // runs the effect that watches the prompt
    await new Promise((r) => setTimeout(r));
    expect(tour.active()).toBeFalse();
    expect(store.text()).toBe('ab.');
  });

  it('never calls generate or experiment during a whole tour', async () => {
    api.experimentRequests.length = 0;
    await tour.start(null);
    for (let i = 1; i < TOUR_STEPS.length; i++) await tour.next();
    await tour.close('finished');
    expect(api.generateRequests).toEqual([]);
    expect(api.experimentRequests).toEqual([]);
  });

  describe('first visit', () => {
    it('starts once, then never again after it is closed', async () => {
      await tour.startIfFirstVisit();
      expect(tour.active()).toBeTrue();
      await tour.close('skipped');
      expect(storage.getItem(TOUR_SEEN_KEY)).not.toBeNull();
      await tour.startIfFirstVisit();
      expect(tour.active()).toBeFalse();
    });

    it('does not start when the key exists', async () => {
      storage.setItem(TOUR_SEEN_KEY, '1');
      await tour.startIfFirstVisit();
      expect(tour.active()).toBeFalse();
    });

    it('does not start by itself when storage throws, but can be started by hand', async () => {
      await setup(throwingStorage);
      await tour.startIfFirstVisit();
      expect(tour.active()).toBeFalse();
      await tour.start(null);
      expect(tour.active()).toBeTrue();
      await tour.close('skipped');
      expect(tour.active()).toBeFalse();
    });

    it('can be reopened after it was seen', async () => {
      storage.setItem(TOUR_SEEN_KEY, '1');
      await tour.start(null);
      expect(tour.active()).toBeTrue();
    });
  });
});
