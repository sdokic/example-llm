import { ComponentFixture, TestBed } from '@angular/core/testing';
import { ApiService } from '../api/api.service';
import { ModelStore } from '../state/model.store';
import { StubApi } from '../testing/stub-api';
import { Experiments } from './experiments';

describe('Experiments', () => {
  let fixture: ComponentFixture<Experiments>;
  let store: ModelStore;
  let api: StubApi;
  let el: HTMLElement;

  beforeEach(async () => {
    api = new StubApi();
    await TestBed.configureTestingModule({
      imports: [Experiments],
      providers: [{ provide: ApiService, useValue: api }],
    }).compileComponents();
    store = TestBed.inject(ModelStore);
    await store.load();
    // The tests below depend on this text, not on the app's default prompt.
    await store.setText('hello.', true);
    fixture = TestBed.createComponent(Experiments);
    el = fixture.nativeElement;
    fixture.detectChanges();
  });

  const button = (text: string) =>
    Array.from(el.querySelectorAll('button')).find((b) => b.textContent?.trim() === text) as HTMLButtonElement;
  const input = (id: string) => el.querySelector<HTMLInputElement>('#' + id)!;
  const select = (id: string) => el.querySelector<HTMLSelectElement>('#' + id)!;

  async function type(field: HTMLInputElement, value: string): Promise<void> {
    field.value = value;
    field.dispatchEvent(new Event('input'));
    await fixture.whenStable();
    fixture.detectChanges();
  }

  async function choose(field: HTMLSelectElement, value: string): Promise<void> {
    field.value = value;
    field.dispatchEvent(new Event('change'));
    await fixture.whenStable();
    fixture.detectChanges();
  }

  it('says that experiments run on a copy and that the weights are trained on a toy grammar', () => {
    expect(el.textContent).toContain('temporary');
    expect(el.textContent).toContain('not changed');
    expect(el.textContent).toContain('toy grammar');
    expect(el.textContent).not.toContain('untrained');
  });

  it('has one switch per head, with the count from the model', () => {
    expect(el.querySelectorAll('input[role="switch"]').length).toBe(1);
    expect(el.textContent).toContain('Switch off head 0');
  });

  it('adds and removes an ablation with the switch and sends it to the API', async () => {
    input('exp-head-0').click();
    await fixture.whenStable();
    fixture.detectChanges();
    expect(api.experimentRequests.at(-1)!.modifications).toEqual([{ kind: 'ablateHead', head: 0 }]);
    expect(el.textContent).toContain('Head 0 switched off');
    expect(input('exp-head-0').checked).toBeTrue();

    input('exp-head-0').click();
    await fixture.whenStable();
    fixture.detectChanges();
    expect(store.modifications()).toEqual([]);
  });

  describe('weight editor', () => {
    it('keeps the button disabled until tensor, index and value are valid, and says why', async () => {
      expect(button('Add weight change').disabled).toBeTrue();
      expect(el.textContent).toContain('Choose a tensor');

      await choose(select('exp-tensor'), 'tok_emb');
      await type(input('exp-index'), '8'); // tok_emb has 8 values: 0 to 7
      expect(button('Add weight change').disabled).toBeTrue();
      expect(el.textContent).toContain('0 to 7');

      await type(input('exp-index'), '3');
      expect(el.textContent).toContain('Enter a new value');
      await type(input('exp-value'), '1.5');
      expect(button('Add weight change').disabled).toBeFalse();
    });

    it('shows the current loaded value so the user knows what changes', async () => {
      await choose(select('exp-tensor'), 'tok_emb');
      await type(input('exp-index'), '1');
      expect(el.textContent).toContain('Current value: -0.200');
    });

    it('rejects an index that is not a whole number', async () => {
      await choose(select('exp-tensor'), 'tok_emb');
      await type(input('exp-index'), '1.5');
      await type(input('exp-value'), '1');
      expect(button('Add weight change').disabled).toBeTrue();
    });

    it('adds the change and lists it', async () => {
      await choose(select('exp-tensor'), 'tok_emb');
      await type(input('exp-index'), '3');
      await type(input('exp-value'), '1.5');
      button('Add weight change').click();
      await fixture.whenStable();
      fixture.detectChanges();
      expect(api.experimentRequests.at(-1)!.modifications).toEqual([
        { kind: 'editWeight', tensor: 'tok_emb', index: 3, value: 1.5 },
      ]);
      expect(el.textContent).toContain('tok_emb[ 3 ] set to 1.5');
    });

    it('is filled by a cell picked in the parameter map', async () => {
      store.editTarget.set({ tensor: 'ln_f.gain', index: 1 });
      await fixture.whenStable();
      fixture.detectChanges();
      expect(select('exp-tensor').value).toBe('ln_f.gain');
      expect(input('exp-index').value).toBe('1');
    });

    it('warns that tok_emb is used for both input and output', async () => {
      expect(el.textContent).not.toContain('used twice');
      await choose(select('exp-tensor'), 'tok_emb');
      expect(el.textContent).toContain('used twice');
    });
  });

  describe('character editor', () => {
    it('needs a position inside the text and a character', async () => {
      expect(button('Add replacement').disabled).toBeTrue();
      await type(input('exp-position'), '6'); // the text "hello." has positions 0 to 5
      expect(el.textContent).toContain('0 to 5');
      await type(input('exp-position'), '1');
      await choose(select('exp-char'), 'b');
      expect(button('Add replacement').disabled).toBeFalse();
    });

    it('adds the replacement and describes it with the original character', async () => {
      await type(input('exp-position'), '1');
      await choose(select('exp-char'), 'b');
      button('Add replacement').click();
      await fixture.whenStable();
      fixture.detectChanges();
      expect(api.experimentRequests.at(-1)!.modifications).toEqual([
        { kind: 'swapToken', position: 1, character: 'b' },
      ]);
      expect(el.textContent).toContain("Position 1: 'e' replaced by 'b'");
    });
  });

  it('removes a single change and resets all', async () => {
    await store.addModification({ kind: 'ablateHead', head: 0 });
    await store.addModification({ kind: 'swapToken', position: 0, character: 'b' });
    fixture.detectChanges();
    expect(el.querySelectorAll('.list-group-item').length).toBe(2);

    (el.querySelector('.list-group-item button') as HTMLButtonElement).click();
    await fixture.whenStable();
    fixture.detectChanges();
    expect(el.querySelectorAll('.list-group-item').length).toBe(1);

    button('Reset all').click();
    await fixture.whenStable();
    fixture.detectChanges();
    expect(store.modifications()).toEqual([]);
    expect(el.textContent).toContain('None yet');
  });

  it('shows both probability rows for the selected position, and follows the position', async () => {
    await store.addModification({ kind: 'ablateHead', head: 0 });
    fixture.detectChanges();
    expect(el.querySelectorAll('app-probability-compare li').length).toBe(4);
    expect(el.textContent).toContain('After position 1'); // last position of "ab" fixture

    store.selectPosition(0);
    fixture.detectChanges();
    expect(el.textContent).toContain('After position 0');
  });

  it('shows the server message when a request is rejected', async () => {
    api.experimentError = 'Head 0 does not exist.';
    await store.addModification({ kind: 'ablateHead', head: 0 });
    fixture.detectChanges();
    expect(el.querySelector('[data-testid="mod-issue"]')!.textContent).toContain('Head 0 does not exist.');
    expect(el.querySelector('app-probability-compare')).toBeNull();
  });

  it('does not change the baseline views', async () => {
    const forward = store.forward();
    await store.addModification({ kind: 'ablateHead', head: 0 });
    expect(store.forward()).toBe(forward);
  });
});
