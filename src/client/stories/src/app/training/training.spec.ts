import { ComponentFixture, TestBed } from '@angular/core/testing';
import { Router, provideRouter } from '@angular/router';
import { TrainingRunResponse } from '../api/models';
import { ApiUnreachableError, StoriesApi } from '../api/stories-api.service';
import { App } from '../app';
import { routes } from '../app.routes';
import { StubApi, trainingRows, trainingRunResponse } from '../testing/fixtures';
import { describeLoss, describeSchedule } from './chart-description';
import { nearestIndex, niceMax, ticks, xOf, yOf, LOSS_FRAME } from './chart-layout';
import { TrainingStore } from './training.store';

const el = (f: ComponentFixture<unknown>) => f.nativeElement as HTMLElement;
const q = (f: ComponentFixture<unknown>, sel: string) => el(f).querySelector(sel) as HTMLElement | null;
const qa = (f: ComponentFixture<unknown>, sel: string) => Array.from(el(f).querySelectorAll(sel)) as HTMLElement[];
const text = (f: ComponentFixture<unknown>, sel: string) => q(f, sel)?.textContent?.replace(/\s+/g, ' ').trim();

async function start(configure?: (api: StubApi) => void): Promise<{ f: ComponentFixture<App>; api: StubApi; store: TrainingStore }> {
  const api = new StubApi();
  configure?.(api);
  TestBed.configureTestingModule({ providers: [{ provide: StoriesApi, useValue: api }, provideRouter(routes)] });
  const f = TestBed.createComponent(App);
  await TestBed.inject(Router).navigateByUrl('/training');
  f.detectChanges();
  await f.whenStable();
  f.detectChanges();
  await new Promise((r) => setTimeout(r, 20));
  f.detectChanges();
  return { f, api, store: TestBed.inject(TrainingStore) };
}

describe('chart layout', () => {
  it('maps steps and values to the frame without leaving it', () => {
    expect(xOf(LOSS_FRAME, 0, 400)).toBe(LOSS_FRAME.left);
    expect(xOf(LOSS_FRAME, 400, 400)).toBe(LOSS_FRAME.width - LOSS_FRAME.right);
    expect(yOf(LOSS_FRAME, 0, 10)).toBe(LOSS_FRAME.height - LOSS_FRAME.bottom);
    expect(yOf(LOSS_FRAME, 10, 10)).toBe(LOSS_FRAME.top);
    expect(xOf(LOSS_FRAME, 200, 400)).toBeGreaterThan(xOf(LOSS_FRAME, 100, 400));
  });

  it('chooses readable ticks and a maximum that holds the value', () => {
    expect(ticks(8, 4)).toEqual([0, 2, 4, 6, 8]);
    expect(ticks(6000, 5)).toEqual([0, 2000, 4000, 6000]);
    expect(niceMax(8.32, 4)).toBe(10);
    expect(niceMax(0.0021, 4)).toBeGreaterThanOrEqual(0.0021);
    expect(ticks(0.0025, 4)).toEqual([0, 0.001, 0.002]);
  });

  it('finds the nearest row to a position', () => {
    expect(nearestIndex([10, 20, 30], 26)).toBe(2);
    expect(nearestIndex([10, 20, 30], 11)).toBe(0);
  });
});

describe('chart descriptions', () => {
  it('names the start, the end, the lowest validation loss and its step, and validation above training', () => {
    const d = describeLoss(trainingRows(), 8.32);
    expect(d).toContain('Training loss goes from 7.40 at step 50 to 3.20 at step 400');
    expect(d).toContain('random would have a loss of 8.32');
    expect(d).toContain('measured 1 times');
    expect(d).toContain('Its lowest value is 5.35 at step 250');
    expect(d).toContain('above the training loss');
  });

  it('says when the validation loss was not measured and handles an empty log', () => {
    const rows = trainingRows().map((r) => ({ ...r, validationLoss: null }));
    expect(describeLoss(rows, 8.32)).toContain('not measured');
    expect(describeLoss([], 8.32)).toContain('no rows');
  });

  it('describes the schedule from the rows', () => {
    const d = describeSchedule(trainingRows(), 300);
    expect(d).toContain('first 300 steps');
    expect(d).toContain('highest logged value');
  });
});

describe('Training screen', () => {
  it('shows the run facts from the response', async () => {
    const { f } = await start();
    const list = text(f, '[data-testid=summary-list]')!;
    expect(list).toContain('1,331,968 parameters');
    expect(list).toContain('6,000 training steps of 16 windows each');
    expect(list).toContain('12.3 million tokens seen (about 2.5 passes over the 5,014,130-token training slice)');
    expect(list).toContain('36 minutes');
    expect(text(f, '[data-testid=final-validation]')).toBe('2.52');
    expect(list).toContain('8.32 for a model that guesses at random');
  });

  it('explains perplexity in a sentence and compares with the random guess', async () => {
    const { f } = await start();
    expect(text(f, '[data-testid=perplexity]')).toContain('as unsure as if it were choosing among about 12.4 equally likely tokens');
    expect(text(f, '[data-testid=comparison]')).toBe('Random guess: 4,096. This model: about 12.4.');
  });

  it('draws the loss chart with a dashed validation line, square markers only where measured and a labelled random line', async () => {
    const { f } = await start();
    const rows = trainingRows();
    const chart = q(f, '[data-testid=loss-chart]')!;
    const train = chart.querySelector('[data-testid=train-line]')!.getAttribute('points')!.split(' ');
    expect(train.length).toBe(rows.length);
    const xs = train.map((p) => Number(p.split(',')[0]));
    expect(xs).toEqual([...xs].sort((a, b) => a - b)); // monotone in x
    expect(chart.querySelectorAll('[data-testid=validation-marker]').length).toBe(rows.filter((r) => r.validationLoss !== null).length);
    expect(chart.querySelector('[data-testid=validation-line]')!.getAttribute('points')!.split(' ').length).toBe(1);
    expect(text(f, '[data-testid=random-label]')).toBe('random guess: ln(4,096) = 8.32');
    expect(el(f).textContent).toContain('validation loss (dashed line, square markers)');
    expect(el(f).textContent).toContain('training loss (solid line)');
    expect(text(f, '[data-testid=loss-description]')).toContain('Its lowest value is');
  });

  it('puts a point where its row says, with y falling as the loss falls', async () => {
    const { f } = await start();
    const ys = q(f, '[data-testid=train-line]')!.getAttribute('points')!.split(' ').map((p) => Number(p.split(',')[1]));
    expect(ys).toEqual([...ys].sort((a, b) => a - b)); // the loss falls, so y (downwards on the drawing) grows
    const randomY = Number(q(f, '[data-testid=random-line]')!.getAttribute('y1'));
    expect(randomY).toBeLessThan(ys[0]); // 8.32 is above every logged loss
  });

  it('starts with the last report selected and shows its numbers in a readout', async () => {
    const { f } = await start();
    const readout = text(f, '[data-testid=readout]')!;
    expect(readout).toContain('Step 400');
    expect(readout).toContain('training loss 3.2000');
  });

  it('moves the selection with the arrow keys, Home and End', async () => {
    const { f, store } = await start();
    const chart = q(f, '[data-testid=loss-chart]')!;
    const press = (key: string) => {
      chart.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true }));
      f.detectChanges();
    };
    press('Home');
    expect(store.selected()).toBe(0);
    expect(text(f, '[data-testid=readout]')).toContain('Step 50');
    press('ArrowRight');
    expect(store.selected()).toBe(1);
    press('ArrowLeft');
    press('ArrowLeft'); // stays at the first row
    expect(store.selected()).toBe(0);
    press('End');
    expect(store.selected()).toBe(7);
    expect(q(f, '[data-testid=selection-line]')).not.toBeNull();
    expect(chart.getAttribute('tabindex')).toBe('0');
  });

  it('selects the nearest report on a click', async () => {
    const { f, store } = await start();
    const svg = q(f, '[data-testid=loss-chart] svg')!;
    const box = svg.getBoundingClientRect();
    svg.dispatchEvent(new MouseEvent('click', { bubbles: true, clientX: box.left + 1, clientY: box.top + 5 }));
    f.detectChanges();
    expect(store.selected()).toBe(0);
  });

  it('marks the warm-up end and the peak on the learning-rate chart, from the rows', async () => {
    const { f } = await start();
    expect(text(f, '[data-testid=warmup-label]')).toBe('warm-up ends at step 300');
    expect(text(f, '[data-testid=peak-label]')).toContain('peak 0.00200 at step 300');
    expect(text(f, '[data-testid=lr-description]')).toContain('warm-up');
  });

  it('has a table of the same rows, hidden until asked, and pages through them', async () => {
    const rows = Array.from({ length: 45 }, (_, i) => ({ ...trainingRows()[0], step: (i + 1) * 50 }));
    const { f } = await start((a) => (a.trainingRunResult = trainingRunResponse({ rows })));
    expect(q(f, '[data-testid=loss-table]')).toBeNull();
    (q(f, '[data-testid=table-toggle]') as HTMLButtonElement).click();
    f.detectChanges();
    expect(qa(f, '[data-testid=loss-table] tbody tr').length).toBe(20);
    expect(text(f, '[data-testid=table-page]')).toBe('Page 1 of 3');
    const next = qa(f, 'nav[aria-label="Log pages"] button')[1];
    next.click();
    next.click();
    f.detectChanges();
    expect(qa(f, '[data-testid=loss-table] tbody tr').length).toBe(5);
    expect(text(f, '[data-testid=loss-table] tbody tr:first-child td:first-child')).toBe('2050');
    expect(next.hasAttribute('disabled')).toBeTrue();
  });

  it('shows "not measured" in the table, and a table row selects the report', async () => {
    const { f, store } = await start();
    (q(f, '[data-testid=table-toggle]') as HTMLButtonElement).click();
    f.detectChanges();
    expect(text(f, '[data-testid=loss-table] tbody tr:first-child')).toContain('not measured');
    (q(f, 'button[aria-label="Select step 100"]') as HTMLButtonElement).click();
    f.detectChanges();
    expect(store.selected()).toBe(1);
  });

  it('lists the settings with a sentence each and "not recorded" for what the files lack', async () => {
    const { f } = await start();
    const s = text(f, '[data-testid=settings]')!;
    expect(s).toContain('Seed');
    expect(s).toContain('42');
    expect(s).toContain('Updates each weight using running averages');
    expect(s).toContain('Warm-up steps');
    const values = qa(f, '[data-testid=data-value]').map((v) => v.textContent?.trim());
    expect(values[0]).toBe('5,014,130'); // training tokens
    expect(values[2]).toBe('not recorded'); // validation tokens: the file was missing
    expect(s).toContain('The validation line stays above the training line');
  });

  it('shows the API notices and says the result is one run, one seed, one machine', async () => {
    const { f } = await start();
    expect(text(f, '[data-testid=limits]')).toContain('It only continues stories. It is not a chatbot.');
    expect(text(f, '[data-testid=limits]')).toContain('License cdla-sharing-1.0.');
    expect(text(f, '[data-testid=one-run]')).toContain('one run, with one seed, on one machine');
  });

  it('shows the reason and the commands when the run files are missing, and Retry loads again', async () => {
    const missing: TrainingRunResponse = {
      available: false,
      reasonCode: 'log-missing',
      reason: 'The log train-log.csv was not found.',
      howToFix: ['dotnet run -c Release --project src/llm/stories/Llm.Stories.Trainer -- train'],
      run: null,
    };
    const { f, api } = await start((a) => (a.trainingRunResult = missing));
    expect(text(f, '[data-testid=training-missing]')).toContain('The log train-log.csv was not found.');
    expect(text(f, '[data-testid=training-missing]')).toContain('Llm.Stories.Trainer -- train');
    expect(q(f, '[data-testid=run-summary]')).toBeNull();

    api.trainingRunResult = trainingRunResponse();
    (q(f, '[data-testid=training-missing] button') as HTMLButtonElement).click();
    await f.whenStable();
    await new Promise((r) => setTimeout(r, 20));
    f.detectChanges();
    expect(q(f, '[data-testid=run-summary]')).not.toBeNull();
  });

  it('shows an error with Retry when the API cannot be reached', async () => {
    const { f } = await start((a) => (a.trainingRunFn = () => Promise.reject(new ApiUnreachableError('down'))));
    expect(text(f, '[data-testid=training-failed]')).toContain('down');
  });

  it('ignores an older answer that arrives after a newer one', async () => {
    const { store, api } = await start();
    const resolvers: ((r: TrainingRunResponse) => void)[] = [];
    api.trainingRunFn = () => new Promise((resolve) => resolvers.push(resolve));
    const first = store.load();
    const second = store.load();
    resolvers[1](trainingRunResponse({ step: 222 }));
    await second;
    resolvers[0](trainingRunResponse({ step: 111 }));
    await first;
    expect(store.run()?.step).toBe(222);
  });
});
