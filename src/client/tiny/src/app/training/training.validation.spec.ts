import { ComponentFixture, TestBed } from '@angular/core/testing';
import { ApiService, ValidationError } from '../api/api.service';
import { TrainingService } from '../api/training.service';
import { ModelStore } from '../state/model.store';
import { StubApi } from '../testing/stub-api';
import { StubTraining } from '../testing/stub-training';
import { Training } from './training';

describe('Training validation and presets', () => {
  let service: StubTraining;
  let fixture: ComponentFixture<Training>;
  let el: HTMLElement;

  const button = (label: string) =>
    [...el.querySelectorAll('button')].find((b) => b.textContent?.trim() === label) as HTMLButtonElement;
  const input = (id: string) => el.querySelector(`#t-${id}`) as HTMLInputElement;
  const error = (id: string) => el.querySelector(`[data-testid="error-${id}"]`)!.textContent!.trim();

  async function settle(): Promise<void> {
    fixture.detectChanges();
    await fixture.whenStable();
    fixture.detectChanges();
  }

  async function type(id: string, value: string): Promise<void> {
    input(id).value = value;
    input(id).dispatchEvent(new Event('input'));
    await settle();
  }

  beforeEach(async () => {
    service = new StubTraining();
    await TestBed.configureTestingModule({
      imports: [Training],
      providers: [
        { provide: TrainingService, useValue: service },
        { provide: ApiService, useValue: new StubApi() },
      ],
    }).compileComponents();
    await TestBed.inject(ModelStore).load();
    fixture = TestBed.createComponent(Training);
    el = fixture.nativeElement;
    await settle();
  });

  it('opens no connection for an invalid learning rate, explains it and focuses the field', async () => {
    await type('learningRate', '0');
    button('Start').click();
    await settle();
    expect(service.subscriptions).toBe(0);
    expect(error('learningRate')).toContain('above 0');
    expect(input('learningRate').getAttribute('aria-invalid')).toBe('true');
    expect(input('learningRate').getAttribute('aria-describedby')).toContain('t-learningRate-error');
    expect(el.querySelector('[data-testid="reason"]')!.textContent).toContain('fix the fields');
    expect(document.activeElement).toBe(input('learningRate'));
  });

  it('accepts a learning rate just above zero', async () => {
    await type('learningRate', '0.00001');
    button('Start').click();
    await settle();
    expect(service.requests[0].learningRate).toBe(0.00001);
  });

  it('keeps a blank field omitted so the server default applies', async () => {
    await type('steps', '');
    button('Start').click();
    await settle();
    expect(service.requests[0].steps).toBeUndefined();
  });

  it('shows every structured server error beside its field and keeps the typed values', async () => {
    button('Start').click();
    await settle();
    service.failWith(new ValidationError('Invalid training request', { steps: ['too big'], learningRate: ['too small'], batchSize: ['odd'] }));
    await settle();
    expect(error('steps')).toBe('too big');
    expect(error('learningRate')).toBe('too small');
    expect(el.querySelector('[data-testid="summary"]')!.textContent).toContain('batchSize: odd');
    expect(input('steps').value).toBe('6000');
    expect(button('Start').disabled).toBeFalse();
    await type('steps', '100');
    expect(error('steps')).toBe('');
    expect(error('learningRate')).toBe('too small');
  });

  it('shows a worker or busy failure as a general error, not on a field', async () => {
    button('Start').click();
    await settle();
    service.fail('A training run is already in progress.');
    await settle();
    expect(el.querySelector('[data-testid="train-error"]')!.textContent).toContain('already in progress');
    expect(error('steps')).toBe('');
  });

  it('applies the quick trial without starting a run and marks an edit as Custom', async () => {
    button('Quick trial').click();
    await settle();
    expect(service.subscriptions).toBe(0);
    expect(input('steps').value).toBe('200');
    expect(el.querySelector('[data-testid="preset-name"]')!.textContent).toContain('Quick trial');
    await type('seed', '7');
    expect(el.querySelector('[data-testid="preset-name"]')!.textContent).toContain('Custom');
    button('Restore defaults').click();
    await settle();
    expect(input('steps').value).toBe('6000');
    expect(input('seed').value).toBe('42');
  });

  it('cannot apply a preset during a run', async () => {
    button('Start').click();
    await settle();
    expect(button('Quick trial').disabled).toBeTrue();
    expect(button('Restore defaults').disabled).toBeTrue();
  });
});
