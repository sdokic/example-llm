import { TestBed } from '@angular/core/testing';
import { ApiService } from '../api/api.service';
import { StubApi } from '../testing/stub-api';
import { ModelStore } from './model.store';

describe('ModelStore', () => {
  let api: StubApi;
  let store: ModelStore;

  beforeEach(() => {
    api = new StubApi();
    TestBed.configureTestingModule({ providers: [{ provide: ApiService, useValue: api }] });
    store = TestBed.inject(ModelStore);
  });

  it('loads model and weights and runs the first forward pass', async () => {
    await store.load();
    expect(store.model()?.totalParameters).toBe(10);
    expect(store.forward()).not.toBeNull();
    expect(store.position()).toBe(1); // last token
  });

  it('puts all weights in one flat array with offsets by name', async () => {
    await store.load();
    const flat = store.flat()!;
    expect(flat.values.length).toBe(10);
    expect(flat.tensors.map((t) => [t.name, t.offset])).toEqual([
      ['tok_emb', 0],
      ['ln_f.gain', 8],
    ]);
  });

  it('keeps the server message when the forward pass is rejected', async () => {
    await store.load();
    api.forwardError = 'Character X is not allowed.';
    await store.setText('X');
    expect(store.forwardError()).toBe('Character X is not allowed.');
    expect(store.forward()).toBeNull();
  });

  it('clears the trace for empty text without calling the API', async () => {
    await store.load();
    await store.setText('');
    expect(store.forward()).toBeNull();
    expect(store.forwardError()).toBeNull();
  });

  it('highlights the tensors of the selected stage, plus a selected tensor', () => {
    store.selectStage(1);
    expect([...store.highlight()]).toEqual(['tok_emb', 'pos_emb']);
    store.selectedTensor.set('ln_f.gain');
    expect(store.highlight().has('ln_f.gain')).toBeTrue();
  });

  it('keeps the stage index in range', () => {
    store.stepStage(-1);
    expect(store.stageIndex()).toBe(0);
    store.selectStage(999);
    expect(store.stageIndex()).toBeGreaterThan(0);
    const last = store.stageIndex();
    store.stepStage(1);
    expect(store.stageIndex()).toBe(last);
  });

  it('shows a readable error when loading fails', async () => {
    spyOn(api, 'getModel').and.returnValue(
      new (await import('rxjs')).Observable((s) => s.error(new Error('boom'))),
    );
    await store.load();
    expect(store.loadError()).toBe('boom');
    expect(store.model()).toBeNull();
  });
});
