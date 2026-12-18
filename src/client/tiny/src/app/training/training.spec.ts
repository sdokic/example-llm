import { ComponentFixture, TestBed } from '@angular/core/testing';
import { ApiService } from '../api/api.service';
import { TrainingService } from '../api/training.service';
import { ModelStore } from '../state/model.store';
import { StubApi } from '../testing/stub-api';
import { StubTraining } from '../testing/stub-training';
import { COMPLETED, STARTED, progress, snapshot } from './training.store.spec';
import { Training } from './training';
import { TrainingStore } from './training.store';

describe('Training section', () => {
  let service: StubTraining;
  let fixture: ComponentFixture<Training>;
  let el: HTMLElement;

  const button = (label: string) =>
    [...el.querySelectorAll('button')].find((b) => b.textContent?.trim() === label) as HTMLButtonElement;

  async function update(): Promise<void> {
    fixture.detectChanges();
    await fixture.whenStable();
    fixture.detectChanges();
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
    await update();
  });

  const card = (name: string) => el.querySelector(`[data-testid="${name}"]`)!;

  it('shows four idle placeholders without a fabricated report or losses', () => {
    expect(card('training-summary').querySelectorAll('dl').length).toBe(4);
    expect(card('step-card').textContent).toContain('No run yet');
    expect(card('training-loss-card').textContent).toContain('—');
    expect(card('validation-loss-card').textContent).toContain('—');
    expect(card('training-change').textContent).toContain('Unavailable');
    expect(card('training-summary').closest('[aria-live]')).toBeNull();
  });

  it('shows separate signed changes from step 0 without confusing the weight snapshot or uniform reference', async () => {
    button('Start').click();
    service.emit(STARTED);
    service.emit(snapshot(0));
    service.emit(progress(0, 3));
    await update();
    expect(card('training-change').textContent).toContain('0.0000 (unchanged)');
    service.emit({ ...progress(50, 2), validationLoss: 4 });
    await update();
    expect(card('training-change').textContent).toContain('-1.0000 (lower)');
    expect(card('validation-change').textContent).toContain('+0.9000 (higher)');
    expect(card('training-loss-card').textContent).toContain('Report · step 50');
    expect(card('validation-loss-card').textContent).toContain('4.0000');
    expect(card('loss-change-card').textContent).toContain('Current minus step 0, in loss units');
  });

  it('does not invent a loss baseline from a snapshot or a later report', async () => {
    button('Start').click();
    service.emit(STARTED);
    service.emit(snapshot(0));
    service.emit(progress(50, 2));
    await update();
    expect(card('loss-change-card').textContent).toContain('Step-0 loss report unavailable');
    expect(card('training-change').textContent).toContain('Unavailable');
    expect(card('training-loss-card').textContent).toContain('2.0000');
  });

  it('prefers final losses to an older progress report and identifies the final step', async () => {
    button('Start').click();
    service.emit(STARTED);
    service.emit(progress(0, 3));
    service.emit(progress(50, 2));
    service.emit(COMPLETED);
    await update();
    expect(card('training-loss-card').textContent).toContain('0.4000');
    expect(card('validation-loss-card').textContent).toContain('0.5000');
    expect(card('training-loss-card').textContent).toContain('Final · step 100');
    expect(card('step-card').textContent).toContain('final report at step 100 of 100');
    expect(card('training-change').textContent).toContain('-2.6000 (lower)');
    expect(TestBed.inject(TrainingStore).latest()!.step).toBe(50);
  });

  for (const ending of ['stop', 'failure']) it(`retains summary data on ${ending} and clears it for a new run and Reset`, async () => {
    button('Start').click();
    service.emit(STARTED);
    service.emit(progress(0, 3));
    service.emit(progress(50, 2));
    await update();
    if (ending === 'stop') button('Stop').click(); else service.fail('Sample failure');
    await update();
    expect(card('training-change').textContent).toContain('-1.0000 (lower)');
    expect(card('step-card').textContent).toContain('step 50');
    button('Start').click();
    await update();
    expect(card('training-loss-card').textContent).toContain('—');
    expect(card('loss-change-card').textContent).toContain('Unavailable');
    service.emit(STARTED);
    service.emit(progress(0, 5));
    service.emit(progress(50, 4));
    await update();
    expect(card('training-change').textContent).toContain('-1.0000 (lower)');
    button('Stop').click();
    await update();
    button('Reset').click();
    await update();
    expect(card('step-card').textContent).toContain('No run yet');
    expect(card('training-loss-card').textContent).toContain('—');
    expect(card('loss-change-card').textContent).toContain('Unavailable');
  });

  it('says what it does and makes no hub connection while idle', () => {
    expect(el.textContent).toContain('new model from random weights');
    expect(el.textContent).toContain('data/weights.json');
    expect(service.subscriptions).toBe(0);
    expect(button('Start').disabled).toBeFalse();
    expect(button('Stop').disabled).toBeTrue();
  });

  it('has a label on every field, filled with the defaults', () => {
    for (const id of ['t-seed', 't-steps', 't-learningRate']) {
      expect(el.querySelector(`label[for="${id}"]`)).not.toBeNull();
    }
    expect((el.querySelector('#t-seed') as HTMLInputElement).value).toBe('42');
    expect((el.querySelector('#t-steps') as HTMLInputElement).value).toBe('6000');
    expect((el.querySelector('#t-learningRate') as HTMLInputElement).value).toBe('0.01');
  });

  it('disables the fields and Start while running, and enables Stop', async () => {
    button('Start').click();
    await update();

    expect(service.subscriptions).toBe(1);
    expect(button('Start').disabled).toBeTrue();
    expect(button('Stop').disabled).toBeFalse();
    expect(button('Reset').disabled).toBeTrue();
    for (const id of ['t-seed', 't-steps', 't-learningRate']) {
      expect((el.querySelector(`#${id}`) as HTMLInputElement).disabled).toBeTrue();
    }
  });

  it('shows the step, the progress bar, the latest losses and the uniform guess while running', async () => {
    button('Start').click();
    service.emit(STARTED);
    service.emit(progress(50, 1.5));
    await update();

    expect(el.querySelector('[data-testid="train-step"]')?.textContent).toContain('loss report at step 50 of 100');
    const bar = el.querySelector('[role="progressbar"]') as HTMLElement;
    expect(bar.getAttribute('aria-valuenow')).toBe('50');
    expect(el.querySelector('[data-testid=training-loss-card]')?.textContent).toContain('1.5000');
    expect(el.querySelector('[data-testid=validation-loss-card]')?.textContent).toContain('1.6000');
    expect(el.textContent).toContain('Uniform guess loss: 3.3322');
  });

  it('draws the chart with legend, summary and table, the map of the training copy and the samples', async () => {
    button('Start').click();
    service.emit(STARTED);
    service.emit(progress(0, 3.3));
    service.emit(snapshot(50));
    service.emit(progress(50, 1.5));
    await update();

    expect(el.querySelector('polyline.loss-train')).not.toBeNull();
    expect(el.querySelector('polyline.loss-val')).not.toBeNull();
    expect(el.querySelector('line.loss-ref')).not.toBeNull();
    expect(el.querySelector('[data-testid="loss-summary"]')?.textContent).toContain('training loss 1.5000');
    expect(el.querySelector('[aria-label="Legend"]')?.textContent).toContain('Validation loss');
    expect(el.querySelectorAll('details table tbody tr').length).toBeGreaterThanOrEqual(2);
    expect(el.querySelector('app-param-canvas')).not.toBeNull();
    expect(el.textContent).toContain('training copy');
    expect(el.querySelector('[data-testid="latest-sample"]')?.textContent).toBe('sample 50');
  });

  it('says completed and shows the final losses, then allows a new run', async () => {
    button('Start').click();
    service.emit(STARTED);
    service.emit(progress(100, 0.4));
    service.emit(COMPLETED);
    await update();

    expect(el.querySelector('[data-testid="train-state"]')?.textContent).toContain('Completed');
    expect(el.querySelector('[data-testid="final-losses"]')?.textContent).toContain('0.4000');
    expect(button('Start').disabled).toBeFalse();
    expect(button('Stop').disabled).toBeTrue();
    expect(service.open).toBe(0);
  });

  it('says stopped and keeps the chart after Stop', async () => {
    button('Start').click();
    service.emit(STARTED);
    service.emit(progress(50, 1.5));
    await update();

    button('Stop').click();
    await update();

    expect(el.querySelector('[data-testid="train-state"]')?.textContent).toContain('Stopped at step 50');
    expect(el.querySelector('polyline.loss-train') ?? el.querySelector('circle.loss-train-mark')).not.toBeNull();
    expect(service.open).toBe(0);
  });

  it('shows the server message when the run fails and a connection error does not break the page', async () => {
    button('Start').click();
    service.fail('The training service is not reachable.');
    await update();

    expect(el.querySelector('[data-testid="train-error"]')?.textContent).toContain('not reachable');
    expect(el.querySelector('[data-testid="train-state"]')?.textContent).toContain('Failed');
    expect(button('Start').disabled).toBeFalse();
  });

  it('Reset clears the chart, the map and the samples', async () => {
    button('Start').click();
    service.emit(STARTED);
    service.emit(progress(50, 1.5));
    service.emit(snapshot(50));
    service.emit(COMPLETED);
    await update();

    button('Reset').click();
    await update();

    expect(el.querySelector('app-param-canvas')).toBeNull();
    expect(el.querySelector('[data-testid="latest-sample"]')).toBeNull();
    expect(el.querySelector('polyline.loss-train')).toBeNull();
  });

  it('keeps the live region out of the progress updates', async () => {
    button('Start').click();
    await update();
    const live = el.querySelector('[aria-live="polite"][data-testid="announcement"]') as HTMLElement;
    service.emit(STARTED);
    await update();
    const before = live.textContent;
    expect(before).toBe('Training started.');

    service.emit(progress(50, 1.5));
    service.emit(snapshot(50));
    await update();

    expect(live.textContent).toBe(before);
    expect(el.querySelector('[data-testid="train-step"]')?.closest('[aria-live]')).toBeNull();
  });

  it('shows connecting and waiting as separate states without training time or a started message', async () => {
    button('Start').click();
    await update();
    const state = () => el.querySelector('[data-testid="train-state"]')?.textContent;
    expect(state()).toContain('Connecting');
    expect(el.querySelector('[data-testid="train-elapsed"]')).toBeNull();
    expect(el.querySelector('[data-testid="announcement"]')?.textContent).not.toContain('Training started');
    expect(button('Stop').disabled).toBeFalse();
    expect(button('Start').disabled).toBeTrue();

    service.emit({ type: 'connected' });
    await update();
    expect(state()).toContain('Waiting for the server to start training');
    expect(el.querySelector('[data-testid="train-elapsed"]')).toBeNull();

    service.emit(STARTED);
    await update();
    expect(state()).toContain('Training.');
    expect(el.querySelector('[data-testid="train-elapsed"]')?.textContent).toContain('Training time 0:00');
  });

  it('can stop while waiting and says training never started', async () => {
    button('Start').click();
    service.emit({ type: 'connected' });
    await update();
    button('Stop').click();
    await update();
    expect(el.querySelector('[data-testid="train-state"]')?.textContent).toContain('Stopped before training started');
  });

  it('keeps the map and the sample on loss reports and labels both steps', async () => {
    button('Start').click();
    service.emit(STARTED);
    service.emit(snapshot(0));
    service.emit(progress(0, 3.3));
    service.emit(progress(50, 1.5));
    service.emit(progress(100, 1.2));
    await update();

    const note = el.querySelector('[data-testid="snapshot-note"]')?.textContent ?? '';
    expect(note).toContain('snapshot at step 0');
    expect(note).toContain('latest loss report: step 100');
    expect(note).toContain('not every optimizer step is shown');
    expect(el.querySelector('[data-testid="sample-step"]')?.textContent).toContain('step 0');
    expect(el.querySelector('[data-testid="latest-sample"]')?.textContent).toBe('sample 0');
    expect(el.querySelector('[data-testid="train-step"]')?.textContent).toContain('loss report at step 100 of 100');
  });

  it('shows the training time as minutes and seconds', async () => {
    button('Start').click();
    service.emit(STARTED);
    service.emit(progress(50, 1.5, 65_000));
    await update();
    expect(el.querySelector('[data-testid="train-elapsed"]')?.textContent).toContain('Training time 1:05');
  });

  it('keeps the stream open when the section is destroyed and closes it with the application', async () => {
    button('Start').click();
    await update();
    expect(service.open).toBe(1);

    fixture.destroy();
    expect(service.open).toBe(1); // the store belongs to the app, so a run survives navigation

    TestBed.resetTestingModule(); // destroys the root injector, like closing the app
    expect(service.open).toBe(0);
  });
});
