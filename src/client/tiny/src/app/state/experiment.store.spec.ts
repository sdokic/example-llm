import { TestBed } from '@angular/core/testing';
import { Subject } from 'rxjs';
import { ApiService } from '../api/api.service';
import { ExperimentResponse } from '../api/models';
import { EXPERIMENT } from '../testing/fixtures';
import { StubApi } from '../testing/stub-api';
import { ModelStore, modificationKey } from './model.store';

describe('ModelStore experiments', () => {
  let api: StubApi;
  let store: ModelStore;

  beforeEach(async () => {
    api = new StubApi();
    TestBed.configureTestingModule({ providers: [{ provide: ApiService, useValue: api }] });
    store = TestBed.inject(ModelStore);
    await store.load();
    // The tests below depend on this text, not on the app's default prompt.
    await store.setText('hello.', true);
  });

  it('does not call the API while there are no modifications', () => {
    expect(api.experimentRequests.length).toBe(0);
    expect(store.experiment()).toBeNull();
  });

  it('sends the text and modifications and keeps the result', async () => {
    await store.addModification({ kind: 'ablateHead', head: 0 });
    expect(api.experimentRequests.at(-1)).toEqual({
      text: 'hello.',
      modifications: [{ kind: 'ablateHead', head: 0 }],
    });
    expect(store.experiment()).not.toBeNull();
    expect(store.experimentError()).toBeNull();
  });

  it('replaces a modification that has the same target, since the server allows one per target', async () => {
    await store.addModification({ kind: 'editWeight', tensor: 'tok_emb', index: 2, value: 1 });
    await store.addModification({ kind: 'editWeight', tensor: 'tok_emb', index: 2, value: 5 });
    await store.addModification({ kind: 'editWeight', tensor: 'tok_emb', index: 3, value: 5 });
    expect(store.modifications().length).toBe(2);
    expect(store.modifications()[0]).toEqual(jasmine.objectContaining({ index: 2, value: 5 }));
  });

  it('removes one and resets all, and clears the result when nothing is left', async () => {
    await store.addModification({ kind: 'ablateHead', head: 0 });
    await store.addModification({ kind: 'swapToken', position: 0, character: 'b' });
    await store.removeModification(0);
    expect(store.modifications()).toEqual([{ kind: 'swapToken', position: 0, character: 'b' }]);
    await store.resetModifications();
    expect(store.modifications()).toEqual([]);
    expect(store.experiment()).toBeNull();
  });

  it('runs again when the text changes', async () => {
    await store.addModification({ kind: 'ablateHead', head: 0 });
    const calls = api.experimentRequests.length;
    await store.setText('ab');
    expect(api.experimentRequests.length).toBe(calls + 1);
    expect(api.experimentRequests.at(-1)!.text).toBe('ab');
  });

  it('shows the server message and clears the result when the request is rejected', async () => {
    api.experimentError = 'Head 5 does not exist.';
    await store.addModification({ kind: 'ablateHead', head: 5 });
    expect(store.experimentIssues()['head:5']).toEqual(['Head 5 does not exist.']);
    expect(store.experimentError()).toBeNull();
    expect(store.experiment()).toBeNull();
  });

  it('attaches a nested server error to the modification that was sent, not to its current position', async () => {
    await store.addModification({ kind: 'ablateHead', head: 0 });
    api.experimentError = 'Head 0 is bad.';
    await store.addModification({ kind: 'swapToken', position: 1, character: 'a' });
    // The server named modifications[0], which is the first one that was sent.
    expect(store.experimentIssues()).toEqual({ 'head:0': ['Head 0 is bad.'] });
    api.experimentError = null;
    await store.removeModification(0);
    // A successful request clears the old messages.
    expect(store.experimentIssues()).toEqual({});
  });

  it('does not send a request beyond the advertised maximum', async () => {
    const max = store.model()!.capabilities.experiment.maxModifications;
    for (let i = 0; i < max; i++) await store.addModification({ kind: 'swapToken', position: i, character: 'a' });
    const calls = api.experimentRequests.length;
    await store.addModification({ kind: 'swapToken', position: max, character: 'a' });
    expect(store.modifications().length).toBe(max);
    expect(api.experimentRequests.length).toBe(calls);
  });

  it('never changes the baseline views', async () => {
    const forward = store.forward();
    const weights = store.weights();
    await store.addModification({ kind: 'editWeight', tensor: 'tok_emb', index: 0, value: 9 });
    expect(store.forward()).toBe(forward);
    expect(store.weights()).toBe(weights);
    expect(store.flat()!.values[0]).toBeCloseTo(0.1, 6); // the loaded value, not the edited one
  });

  it('works out the heads and map cells that are modified', async () => {
    await store.addModification({ kind: 'ablateHead', head: 0 });
    await store.addModification({ kind: 'editWeight', tensor: 'ln_f.gain', index: 1, value: 2 });
    expect([...store.ablatedHeads()]).toEqual([0]);
    expect([...store.modifiedCells()]).toEqual([9]); // ln_f.gain starts at offset 8
  });

  it('names the target of each kind', () => {
    expect(modificationKey({ kind: 'ablateHead', head: 1 })).toBe('head:1');
    expect(modificationKey({ kind: 'editWeight', tensor: 'a', index: 2, value: 0 })).toBe('weight:a:2');
    expect(modificationKey({ kind: 'swapToken', position: 3, character: 'x' })).toBe('swap:3');
  });

  it('ignores an older response that arrives after a newer request', async () => {
    const first = new Subject<ExperimentResponse>();
    const second = new Subject<ExperimentResponse>();
    const older: ExperimentResponse = { ...EXPERIMENT };
    const newer: ExperimentResponse = { ...EXPERIMENT };
    spyOn(api, 'experiment').and.returnValues(first, second);

    const a = store.addModification({ kind: 'ablateHead', head: 0 });
    const b = store.addModification({ kind: 'swapToken', position: 0, character: 'b' });
    second.next(newer);
    second.complete();
    await b;
    first.next(older); // arrives late
    first.complete();
    await a;

    expect(store.experiment()).toBe(newer);
  });
});
