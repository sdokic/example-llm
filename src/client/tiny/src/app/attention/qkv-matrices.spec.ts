import { ComponentFixture, TestBed } from '@angular/core/testing';
import { ApiService } from '../api/api.service';
import { ModelStore } from '../state/model.store';
import { FORWARD, MODEL } from '../testing/fixtures';
import { StubApi } from '../testing/stub-api';
import { QkvMatrices } from './qkv-matrices';

describe('QkvMatrices', () => {
  let fixture: ComponentFixture<QkvMatrices>;
  let store: ModelStore;
  let el: HTMLElement;

  // Two heads of size 2 over d_model 4, two tokens. Full tensors are the heads side by side.
  const q = [1, 2, 3, 4, 5, 6, 7, 8];
  const headQ = [[1, 2, 5, 6], [3, 4, 7, 8]];
  const k = q.map((x) => x + 0.5);
  const v = q.map((x) => -x);
  const t = (name: string, shape: number[], values: number[]) => ({ name, shape, values });

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [QkvMatrices],
      providers: [{ provide: ApiService, useValue: new StubApi() }],
    }).compileComponents();
    store = TestBed.inject(ModelStore);
    await store.load();
    store.model.set({ ...MODEL, config: { ...MODEL.config, dModel: 4, heads: 2, headSize: 2 } });
    store.forward.set({
      ...FORWARD,
      trace: [
        t('block0.attn.q', [2, 4], q),
        t('block0.attn.k', [2, 4], k),
        t('block0.attn.v', [2, 4], v),
        t('block0.attn.head0.q', [2, 2], headQ[0]),
        t('block0.attn.head1.q', [2, 2], headQ[1]),
      ],
    });
    fixture = TestBed.createComponent(QkvMatrices);
    el = fixture.nativeElement;
    fixture.detectChanges();
  });

  const tab = (name: string) => el.querySelector(`#qkv-tab-${name}`) as HTMLButtonElement;
  const cells = () => Array.from(el.querySelectorAll('td.qkv-cell')).map((c) => Number(c.getAttribute('title')));

  it('shows one row per token, columns from the config and a band per head', () => {
    expect(el.querySelectorAll('tbody tr').length).toBe(2);
    expect(el.querySelectorAll('thead tr:nth-child(2) th').length).toBe(4);
    const bands = Array.from(el.querySelectorAll('th[colspan]')).map((b) => [b.textContent!.trim(), b.getAttribute('colspan')]);
    expect(bands).toEqual([['Head 0', '2'], ['Head 1', '2']]);
  });

  it('shows the traced Q first, and the columns of each head equal the per-head tensor', () => {
    expect(tab('q').getAttribute('aria-selected')).toBe('true');
    const rows = [cells().slice(0, 4), cells().slice(4, 8)];
    for (let h = 0; h < 2; h++) {
      const fromTable = rows.flatMap((r) => r.slice(h * 2, h * 2 + 2));
      expect(fromTable).toEqual(headQ[h]);
    }
  });

  it('switches to K and V by click and by arrow keys', () => {
    tab('k').click();
    fixture.detectChanges();
    expect(cells()).toEqual(k);
    tab('k').dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight' }));
    fixture.detectChanges();
    expect(tab('v').getAttribute('aria-selected')).toBe('true');
    expect(cells()).toEqual(v);
    expect(el.querySelector('[data-testid="qkv-caption"]')!.textContent).toContain('Value');
    tab('v').dispatchEvent(new KeyboardEvent('keydown', { key: 'Home' }));
    fixture.detectChanges();
    expect(tab('q').getAttribute('aria-selected')).toBe('true');
    tab('q').dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft' }));
    fixture.detectChanges();
    expect(tab('v').getAttribute('aria-selected')).toBe('true');
  });

  it('gives each cell a full-precision title and an accessible name', () => {
    const first = el.querySelector('td.qkv-cell button')!;
    expect(first.getAttribute('aria-label')).toBe('Query, character a, position 0, d0: 1');
  });

  const cellButton = (id: string) => el.querySelector<HTMLButtonElement>(`button[data-cell="${id}"]`)!;
  const panel = () => el.querySelector('[data-testid="qkv-explain"]');

  /** Z and identity-like weights chosen so that row 1 of Q is reproduced. */
  const addInputs = () => {
    const identity = Array.from({ length: 16 }, (_, i) => (i % 5 === 0 ? 1 : 0));
    store.forward.set({ ...store.forward()!, trace: [...store.forward()!.trace, t('block0.ln1', [2, 4], q)] });
    store.weights.set({ tensors: ['q', 'k', 'v'].map((x) => t(`block0.attn.w${x}`, [4, 4], identity)) });
    fixture.detectChanges();
  };

  it('explains a selected number, follows the tab and selects its row', () => {
    addInputs();
    cellButton('1-2').click();
    fixture.detectChanges();
    expect(store.position()).toBe(1);
    expect(cellButton('1-2').getAttribute('aria-pressed')).toBe('true');
    expect(panel()!.textContent).toContain('Head 1');
    expect(panel()!.querySelector('[data-testid="qkv-total"]')!.textContent).toContain('7.000');
    expect(panel()!.querySelector('[role="alert"]')).toBeNull();
    expect(panel()!.querySelectorAll('tbody tr').length).toBe(4);
    expect(panel()!.querySelector('.katex-error')).toBeNull();
    tab('k').click();
    fixture.detectChanges();
    expect(panel()!.querySelector('[role="alert"]')).not.toBeNull(); // this sample's K is not Z times Wk
  });

  it('closes the calculation when the selected number is clicked again', () => {
    addInputs();
    cellButton('1-2').click();
    fixture.detectChanges();
    expect(panel()).not.toBeNull();
    cellButton('1-2').click();
    fixture.detectChanges();
    expect(cellButton('1-2').getAttribute('aria-pressed')).toBe('false');
    expect(panel()).toBeNull();
  });

  it('keeps one tab stop and moves it with the arrow keys', () => {
    const stops = () => el.querySelectorAll('button[data-cell][tabindex="0"]').length;
    expect(stops()).toBe(1);
    cellButton('0-0').dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown' }));
    cellButton('1-0').dispatchEvent(new KeyboardEvent('keydown', { key: 'End' }));
    fixture.detectChanges();
    expect(cellButton('1-3').getAttribute('tabindex')).toBe('0');
    expect(stops()).toBe(1);
  });

  it('clears the selection when its position is gone, and says when values are missing', () => {
    cellButton('1-0').click();
    fixture.detectChanges();
    expect(panel()!.textContent).toContain('unavailable');
    store.forward.set({ ...store.forward()!, tokens: [0], tokenTexts: ['a'] });
    fixture.detectChanges();
    expect(panel()).toBeNull();
  });

  it('selects the position of a row and keeps the tab when the trace changes', () => {
    (el.querySelectorAll('tbody th button')[1] as HTMLButtonElement).click();
    expect(store.position()).toBe(1);
    tab('k').click();
    store.forward.set({ ...store.forward()!, trace: store.forward()!.trace.map((x) => ({ ...x })) });
    fixture.detectChanges();
    expect(tab('k').getAttribute('aria-selected')).toBe('true');
  });

  it('shows an empty state without a trace', () => {
    store.forward.set(null);
    fixture.detectChanges();
    expect(el.querySelector('[data-testid="qkv-empty"]')).not.toBeNull();
    expect(el.querySelector('table')).toBeNull();
  });
});
