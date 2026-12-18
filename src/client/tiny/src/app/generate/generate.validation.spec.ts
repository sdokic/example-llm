import { ComponentFixture, TestBed } from '@angular/core/testing';
import { ApiService, ValidationError } from '../api/api.service';
import { ModelStore } from '../state/model.store';
import { StubApi } from '../testing/stub-api';
import { Generate } from './generate';

describe('Generate validation and presets', () => {
  let fixture: ComponentFixture<Generate>;
  let api: StubApi;
  let el: HTMLElement;

  beforeEach(async () => {
    api = new StubApi();
    await TestBed.configureTestingModule({
      imports: [Generate],
      providers: [{ provide: ApiService, useValue: api }],
    }).compileComponents();
    const store = TestBed.inject(ModelStore);
    await store.load();
    // The tests below depend on this text, not on the app's default prompt.
    await store.setText('hello.', true);
    fixture = TestBed.createComponent(Generate);
    el = fixture.nativeElement;
    fixture.detectChanges();
  });

  const button = (text: string) =>
    Array.from(el.querySelectorAll('button')).find((b) => b.textContent?.trim() === text) as HTMLButtonElement;
  const input = (id: string) => el.querySelector(`#g-${id}`) as HTMLInputElement;
  const error = (id: string) => el.querySelector(`[data-testid="error-${id}"]`)!.textContent!.trim();

  async function settle(): Promise<void> {
    fixture.detectChanges();
    await fixture.whenStable();
    fixture.detectChanges();
  }

  async function type(id: string, value: string): Promise<void> {
    const field = input(id);
    field.value = value;
    field.dispatchEvent(new Event('input'));
    await settle();
  }

  async function blur(id: string): Promise<void> {
    input(id).dispatchEvent(new Event('blur'));
    await settle();
  }

  async function generate(): Promise<void> {
    button('Generate').click();
    await settle();
  }

  const advanced = () => el.querySelector<HTMLDetailsElement>('[data-testid="advanced-settings"]')!;
  const advancedSummary = () => el.querySelector('[data-testid="advanced-summary"]')!.textContent!;
  async function disclose(open: boolean): Promise<void> {
    if (advanced().open !== open) advanced().querySelector('summary')!.click();
    await settle();
  }

  it('starts with advanced settings collapsed and primary controls outside the disclosure', () => {
    expect(advanced().open).toBeFalse();
    for (const id of ['seed', 'topK']) expect(advanced().contains(input(id))).toBeTrue();
    for (const id of ['temperature', 'steps']) expect(advanced().contains(input(id))).toBeFalse();
    expect(advanced().contains(button('Generate'))).toBeFalse();
    expect(advanced().contains(button('Cancel'))).toBeFalse();
    expect(advancedSummary()).toContain('Seed 1');
    expect(advancedSummary()).toContain('Top-k all');
  });

  it('keeps the disclosure open when a setting changes immediately after activation', async () => {
    advanced().querySelector('summary')!.click();
    input('seed').value = '5';
    input('seed').dispatchEvent(new Event('input'));
    await settle();
    expect(advanced().open).toBeTrue();
    expect(advancedSummary()).toContain('Seed 5');
  });

  it('preserves edited settings and request values through disclosure toggles', async () => {
    await disclose(true);
    await type('seed', '42');
    await type('topK', '2');
    await disclose(false);
    expect(advancedSummary()).toContain('Seed 42');
    expect(advancedSummary()).toContain('Top-k 2');
    await disclose(true);
    expect(input('seed').value).toBe('42');
    expect(input('topK').value).toBe('2');
    await disclose(false);
    await generate();
    expect(api.generateRequests[0]).toEqual({ prompt: 'hello.', temperature: 1, seed: 42, topK: 2, steps: 16 });
    expect(advanced().open).toBeFalse();
  });

  for (const [id, value] of [['seed', '1.5'], ['topK', '99']]) {
    it(`reveals an invalid collapsed ${id} before focusing it on submit`, async () => {
      await type(id, value);
      expect(advanced().open).toBeFalse();
      await generate();
      expect(advanced().open).toBeTrue();
      expect(document.activeElement).toBe(input(id));
      expect(api.generateRequests.length).toBe(0);
      await disclose(false);
      await generate();
      expect(advanced().open).toBeTrue();
      expect(document.activeElement).toBe(input(id));
    });
  }

  it('reveals advanced errors even when a primary field is the first invalid field', async () => {
    await type('temperature', '9');
    await type('seed', '1.5');
    await generate();
    expect(advanced().open).toBeTrue();
    expect(error('seed')).toContain('whole number');
    expect(document.activeElement).toBe(input('temperature'));
  });

  it('reveals returned advanced-field errors before focusing them and clears corrected messages', async () => {
    api.generateError = new ValidationError('Invalid request', { topK: ['Choose another top-k.'], seed: ['Choose another seed.'] });
    await generate();
    expect(advanced().open).toBeTrue();
    expect(error('topK')).toContain('Choose another');
    expect(document.activeElement).toBe(input('topK'));
    await type('topK', '2');
    expect(error('topK')).toBe('');
    expect(error('seed')).toContain('Choose another seed');
    await type('seed', '7');
    expect(error('seed')).toBe('');
    expect(advancedSummary()).not.toContain('check settings');
  });

  it('reveals a touched advanced error without moving focus during input', async () => {
    await disclose(true);
    input('seed').focus();
    await type('seed', '1.5');
    await blur('seed');
    expect(advanced().open).toBeTrue();
    expect(document.activeElement).toBe(input('seed'));
    await type('seed', '3');
    expect(document.activeElement).toBe(input('seed'));
    expect(error('seed')).toBe('');
  });

  it('updates collapsed advanced summaries through presets and server defaults without generating', async () => {
    button('Focused').click();
    await settle();
    expect(advanced().open).toBeFalse();
    expect(advancedSummary()).toContain('Top-k 4');
    expect(advancedSummary()).toContain('Seed 0');
    button('Restore defaults').click();
    await settle();
    expect(advanced().open).toBeFalse();
    expect(advancedSummary()).toContain('Top-k all');
    expect(advancedSummary()).toContain('Seed 0');
    expect(api.generateRequests.length).toBe(0);
  });

  it('does not mark untouched fields invalid', () => {
    for (const id of ['temperature', 'topK', 'seed', 'steps']) {
      expect(input(id).getAttribute('aria-invalid')).toBeNull();
      expect(error(id)).toBe('');
    }
  });

  it('shows the allowed range after the field was touched and links it with ARIA', async () => {
    await type('topK', '99');
    await blur('topK');
    expect(error('topK')).toContain('from 1 to 4');
    expect(input('topK').getAttribute('aria-invalid')).toBe('true');
    expect(input('topK').getAttribute('aria-describedby')).toContain('g-topK-error');
    expect(el.querySelector('#g-topK-error')).not.toBeNull();
  });

  it('never calls the API for an invalid submit, explains why and focuses the first invalid field', async () => {
    await type('steps', '1.5');
    await type('temperature', '9');
    await generate();
    expect(api.generateRequests.length).toBe(0);
    expect(el.querySelector('[data-testid="reason"]')!.textContent).toContain('fix the marked settings');
    expect(error('temperature')).toContain('from 0 to 2');
    expect(error('steps')).toContain('whole number');
    expect(document.activeElement).toBe(input('temperature'));
  });

  it('keeps a blank top-k omitted and sends zero temperature as zero', async () => {
    await type('temperature', '0');
    await generate();
    expect(api.generateRequests[0]).toEqual({ prompt: 'hello.', temperature: 0, seed: 1, steps: 16 });
  });

  it('puts every server field error beside its field and keeps the settings', async () => {
    api.generateError = new ValidationError('Invalid request', {
      temperature: ['Temperature must be between 0 and 2.'],
      steps: ['Steps must be between 1 and 64.'],
    });
    await generate();
    expect(error('temperature')).toContain('Temperature must be');
    expect(error('steps')).toContain('Steps must be');
    expect(input('steps').value).toBe('16');
    expect(document.activeElement).toBe(input('temperature'));
  });

  it('clears an obsolete server error when the field changes, and keeps the others', async () => {
    api.generateError = new ValidationError('Invalid request', { temperature: ['t'], steps: ['s'] });
    await generate();
    await type('temperature', '0.5');
    expect(error('temperature')).toBe('');
    expect(error('steps')).toBe('s');
  });

  it('shows messages for unknown fields in a summary and a service failure as a general error', async () => {
    api.generateError = new ValidationError('Invalid request', { colour: ['No such field.'] });
    await generate();
    expect(el.querySelector('[data-testid="summary"]')!.textContent).toContain('colour: No such field.');
    expect(error('steps')).toBe('');
    api.generateError = new Error('The API is not reachable.');
    await generate();
    expect(el.querySelector('.alert-danger')!.textContent).toContain('not reachable');
    expect(error('steps')).toBe('');
  });

  it('applies a preset without generating, shows its values and marks edits as Custom', async () => {
    button('Greedy').click();
    await settle();
    expect(api.generateRequests.length).toBe(0);
    expect(input('temperature').value).toBe('0');
    expect(el.querySelector('[data-testid="preset-name"]')!.textContent).toContain('Greedy');
    await type('steps', '5');
    expect(el.querySelector('[data-testid="preset-name"]')!.textContent).toContain('Custom');
  });

  it('applies Focused with a top-k limited by the vocabulary, and restores the server defaults', async () => {
    button('Focused').click();
    await settle();
    expect(input('temperature').value).toBe('0.7');
    expect(input('topK').value).toBe('4');
    button('Restore defaults').click();
    await settle();
    expect(input('temperature').value).toBe('1');
    expect(input('topK').value).toBe('');
    expect(input('seed').value).toBe('0');
    expect(api.generateRequests.length).toBe(0);
  });

  it('cannot change settings with a preset while a run is active', async () => {
    let release!: () => void;
    api.gate = new Promise<void>((r) => (release = r));
    button('Generate').click();
    await Promise.resolve();
    fixture.detectChanges();
    expect(button('Greedy').disabled).toBeTrue();
    expect(button('Restore defaults').disabled).toBeTrue();
    release();
    await settle();
  });
});
