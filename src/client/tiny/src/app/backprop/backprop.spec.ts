import { ComponentFixture, TestBed } from '@angular/core/testing';
import { ApiService } from '../api/api.service';
import { ModelStore } from '../state/model.store';
import { StubApi } from '../testing/stub-api';
import { Backprop } from './backprop';
import { BackpropStore } from './backprop.store';

describe('Backprop', () => {
  let api: StubApi;
  let fixture: ComponentFixture<Backprop>;
  let el: HTMLElement;
  let store: BackpropStore;

  const update = async () => {
    fixture.detectChanges();
    await fixture.whenStable();
    fixture.detectChanges();
  };
  const byId = (id: string) => el.querySelector(`[data-testid=${id}]`) as HTMLElement | null;
  const button = (text: string) =>
    Array.from(el.querySelectorAll('button')).find((b) => b.textContent?.trim() === text) as HTMLButtonElement;

  beforeEach(async () => {
    api = new StubApi();
    await TestBed.configureTestingModule({ imports: [Backprop], providers: [{ provide: ApiService, useValue: api }] }).compileComponents();
    await TestBed.inject(ModelStore).load();
    store = TestBed.inject(BackpropStore);
    fixture = TestBed.createComponent(Backprop);
    el = fixture.nativeElement;
    document.body.appendChild(el);
    await update();
  });

  afterEach(() => el.remove());

  it('explains the sign, that nothing trains, and the shared token table', () => {
    const notes = byId('bp-notes')!.textContent!;
    expect(notes).toContain('positive');
    expect(notes).toContain('raises the loss');
    expect(notes).toContain('Nothing on this screen trains the model');
    expect(notes).toContain('tok_emb');
    expect(notes).toContain('input');
    expect(notes).toContain('output');
  });

  it('shows each position with its input so far, target, probability and loss, and the mean loss', () => {
    const rows = Array.from(byId('bp-positions')!.querySelectorAll('tbody tr')).map((r) =>
      Array.from(r.querySelectorAll('th, td')).map((c) => c.textContent?.trim()),
    );
    expect(rows[0].slice(0, 5)).toEqual(['0', 'a', 'b', '0.2000', '1.609']);
    expect(rows[1].slice(0, 5)).toEqual(['1', 'ab', '␣', '0.2000', '1.609']);
    expect(byId('bp-mean-loss')!.textContent).toContain('1.609');
  });

  it('lists the stages in reverse order, from the loss', () => {
    const titles = Array.from(byId('bp-stages')!.querySelectorAll('button')).map((b) => b.textContent!.trim());
    expect(titles[0]).toContain('1. Loss');
    expect(titles[titles.length - 1]).toContain('Embeddings');
    expect(byId('bp-stage')!.textContent).toContain('probability - target');
    expect(byId('bp-stages')!.querySelector('[aria-current=step]')).not.toBeNull();
  });

  it('shows the output gradient of the chosen position beside the probability and target, with signs in the text', async () => {
    const rows = () => Array.from(byId('bp-output')!.querySelectorAll('tbody tr')).map((r) => r.textContent!.replace(/\s+/g, ' ').trim());
    expect(rows()[1]).toContain('-0.400');
    expect(rows()[0]).toContain('+0.0500');
    expect(byId('bp-output')!.textContent).toContain('divided by the number of positions');
    (el.querySelectorAll('[data-testid=bp-positions] tbody button')[1] as HTMLButtonElement).click();
    await update();
    expect(rows()[2]).toContain('-0.400');
    expect(store.position()).toBe(1);
  });

  it('shows a stage gradient as a signed table and moves between stages with the keyboard', async () => {
    const stages = byId('bp-stages')!;
    (stages.querySelectorAll('button')[8] as HTMLButtonElement).click();
    await update();
    const cells = Array.from(byId('bp-stage')!.querySelectorAll('app-grad-table td')).map((c) => c.textContent!.trim());
    expect(cells).toContain('+0.0100');
    expect(cells).toContain('-0.0200');
    const first = stages.querySelectorAll('button')[0] as HTMLButtonElement;
    first.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown', bubbles: true, cancelable: true }));
    await update();
    expect(store.stageIndex()).toBe(1);
    first.dispatchEvent(new KeyboardEvent('keydown', { key: 'End', bubbles: true, cancelable: true }));
    await update();
    expect(store.stageIndex()).toBe(8);
  });

  it('shows a gradient map with a table fallback, both selecting the same value', async () => {
    const canvas = el.querySelector('app-param-canvas canvas') as HTMLCanvasElement;
    expect(canvas.getAttribute('aria-label')).toContain('Gradient map');
    expect(el.querySelector('[data-testid=canvas-focus]')!.textContent).toContain('gradient');
    (byId('bp-table-view') as HTMLDetailsElement).open = true;
    await update();
    expect(byId('param-values')!.textContent).toContain('Gradient');
    const select = Array.from(byId('param-values')!.querySelectorAll('button')).find((b) => b.getAttribute('aria-label') === 'Select tok_emb index 1')!;
    select.click();
    await update();
    expect(store.selected()).toEqual({ tensor: 'tok_emb', index: 1 });
    expect(byId('bp-nudge')!.textContent).toContain('tok_emb[ 1 ]');
    expect(byId('bp-selected-gradient')!.textContent).toBe('-0.200');
  });

  it('selects from the map with the keyboard', async () => {
    const canvas = el.querySelector('app-param-canvas canvas') as HTMLCanvasElement;
    canvas.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true, cancelable: true }));
    canvas.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }));
    await update();
    expect(store.selected()).toEqual({ tensor: 'tok_emb', index: 1 });
  });

  it('runs the nudge check and compares predicted and actual change', async () => {
    expect((byId('bp-nudge-button') as HTMLButtonElement).disabled).toBeTrue();
    expect(byId('bp-nudge-empty')).not.toBeNull();
    store.select({ tensor: 'tok_emb', index: 1 });
    await update();
    const nudge = byId('bp-nudge-button') as HTMLButtonElement;
    expect(nudge.disabled).toBeFalse();
    nudge.click();
    await update();
    expect(byId('bp-old')!.textContent).toBe('-0.2');
    expect(byId('bp-new')!.textContent).toBe('-0.201');
    expect(byId('bp-predicted')!.textContent).toContain('+2.00e-4');
    expect(byId('bp-actual')!.textContent).toContain('+2.00e-4');
    expect(byId('bp-new-loss')!.textContent).toContain('1.609200');
    expect(byId('bp-nudge')!.textContent).toContain('approximate');
    expect(byId('bp-nudge')!.textContent).toContain('worse with larger steps');
  });

  it('validates the step and hides an old comparison when it changes', async () => {
    store.select({ tensor: 'tok_emb', index: 1 });
    await update();
    (byId('bp-nudge-button') as HTMLButtonElement).click();
    await update();
    const step = el.querySelector('#bp-step') as HTMLInputElement;
    step.value = '0';
    step.dispatchEvent(new Event('input'));
    await update();
    expect(byId('bp-nudge-result')).toBeNull();
    expect(byId('bp-step-error')!.textContent).toContain('cannot be 0');
    expect((byId('bp-nudge-button') as HTMLButtonElement).disabled).toBeTrue();
    expect(step.getAttribute('aria-invalid')).toBe('true');
  });

  it('tells when rounding leaves the value unchanged, and when it changes it by another amount', async () => {
    store.select({ tensor: 'tok_emb', index: 1 });
    api.nudgeOverride = { step: 1e-12, newValue: -0.2, actualDelta: 0, actualChange: 0 };
    await update();
    (byId('bp-nudge-button') as HTMLButtonElement).click();
    await update();
    expect(byId('bp-rounded')!.textContent).toContain('stayed the same');

    api.nudgeOverride = { step: 0.1, actualDelta: 0.10000002 };
    store.setStep(0.1);
    await update();
    (byId('bp-nudge-button') as HTMLButtonElement).click();
    await update();
    expect(byId('bp-rounded')!.textContent).toContain('0.10000002');
  });

  it('shows the empty, too-short and error states with their own guidance', async () => {
    await store.setText('');
    await update();
    expect(byId('bp-empty')).not.toBeNull();
    await store.setText('a');
    await update();
    expect(byId('bp-short')!.textContent).toContain('at least 2');
    expect(byId('bp-positions')).toBeNull();
    api.backwardError = 500;
    await store.setText('ab ', true);
    await update();
    expect(el.querySelector('#bp-text-error')!.textContent).toContain('Request failed');
    expect(button('Retry')).toBeDefined();
    expect(el.querySelector('#bp-text')!.getAttribute('aria-invalid')).toBe('true');
  });

  it('limits the text box to the length the server published', () => {
    expect(el.querySelector('#bp-text')!.getAttribute('maxlength')).toBe('5');
    expect(el.querySelector('#bp-text-help')!.textContent).toContain('2 to 5 characters');
  });

  it('shows a loading state before the first answer', async () => {
    TestBed.resetTestingModule();
    api = new StubApi();
    api.backwardGate = [];
    await TestBed.configureTestingModule({ imports: [Backprop], providers: [{ provide: ApiService, useValue: api }] }).compileComponents();
    await TestBed.inject(ModelStore).load();
    fixture = TestBed.createComponent(Backprop);
    el = fixture.nativeElement;
    await update();
    expect(byId('bp-loading')).not.toBeNull();
  });
});
