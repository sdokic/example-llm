import { ComponentFixture, TestBed } from '@angular/core/testing';
import { App } from '../app';
import { ApiService } from '../api/api.service';
import { TrainingService } from '../api/training.service';
import { ModelStore } from '../state/model.store';
import { StubApi } from '../testing/stub-api';
import { StubTraining } from '../testing/stub-training';
import { TOUR_STEPS } from './tour-steps';
import { TOUR_AUTO_START, TOUR_SEEN_KEY, TOUR_STORAGE } from './tour.service';

describe('Tour in the app', () => {
  let fixture: ComponentFixture<App>;
  let el: HTMLElement;
  let api: StubApi;
  let seen: Map<string, string>;

  const card = () => el.querySelector('[data-testid=tour-card]') as HTMLElement | null;
  const startButton = () => el.querySelector('[data-testid=take-tour]') as HTMLButtonElement;
  const button = (text: string) =>
    Array.from(card()!.querySelectorAll('button')).find((b) => b.textContent?.trim() === text) as HTMLButtonElement;
  const settle = async () => {
    for (let i = 0; i < 3; i++) {
      fixture.detectChanges();
      await fixture.whenStable();
      await new Promise((r) => setTimeout(r));
    }
    fixture.detectChanges();
  };
  const escape = () => document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));

  async function create(autoStart: boolean, stored: Iterable<[string, string]> = []) {
    TestBed.resetTestingModule();
    api = new StubApi();
    seen = new Map(stored);
    await TestBed.configureTestingModule({
      imports: [App],
      providers: [
        { provide: ApiService, useValue: api },
        { provide: TrainingService, useValue: new StubTraining() },
        { provide: TOUR_AUTO_START, useValue: autoStart },
        {
          provide: TOUR_STORAGE,
          useValue: { getItem: (k: string) => seen.get(k) ?? null, setItem: (k: string, v: string) => seen.set(k, v) },
        },
      ],
    }).compileComponents();
    fixture = TestBed.createComponent(App);
    el = fixture.nativeElement;
    document.body.appendChild(el);
    await settle();
  }

  afterEach(() => el?.remove());

  it('offers Take the tour at all times and opens the card with focus on its heading', async () => {
    await create(false);
    expect(card()).toBeNull();
    startButton().focus();
    startButton().click();
    await settle();
    expect(card()).not.toBeNull();
    expect(card()!.getAttribute('role')).toBe('region');
    expect(card()!.getAttribute('aria-labelledby')).toBe('tour-heading');
    expect(card()!.querySelector('[data-testid=tour-progress]')!.textContent).toContain(`Step 1 of ${TOUR_STEPS.length}`);
    expect(document.activeElement).toBe(card()!.querySelector('#tour-heading'));
    expect(card()!.querySelector('[role=status]')!.textContent).toContain(TOUR_STEPS[0].title);
  });

  it('moves with Next and Back, jumps from the step list, and highlights the target', async () => {
    await create(false);
    startButton().click();
    await settle();
    expect(el.querySelector('.tour-target')).toBe(el.querySelector('[data-tour=tokens]'));
    button('Next').click();
    await settle();
    expect(card()!.textContent).toContain(`Step 2 of ${TOUR_STEPS.length}`);
    expect(el.querySelector('.tour-target')).toBe(el.querySelector('[data-tour=pipeline-stage]'));
    button('Back').click();
    await settle();
    expect(card()!.textContent).toContain('Step 1 of');
    const items = Array.from(card()!.querySelectorAll('details li button')) as HTMLButtonElement[];
    expect(items.length).toBe(TOUR_STEPS.length);
    items[4].click();
    await settle();
    expect(card()!.textContent).toContain('Step 5 of');
    expect((el.querySelector('[data-testid=attention-details]') as HTMLDetailsElement).open).toBeTrue();
    expect(el.querySelector('.tour-target')).toBe(el.querySelector('[data-tour=attention-head-0]'));
  });

  it('closes on Escape, restores the prompt and returns focus to the control', async () => {
    await create(false);
    const store = TestBed.inject(ModelStore);
    const before = store.text();
    startButton().focus();
    startButton().click();
    await settle();
    expect(store.text()).toBe('the cat ');
    escape();
    await settle();
    expect(card()).toBeNull();
    expect(store.text()).toBe(before);
    expect(document.activeElement).toBe(startButton());
    expect(el.querySelector('.tour-target')).toBeNull();
    expect((el.querySelector('[data-testid=attention-details]') as HTMLDetailsElement).open).toBeFalse();
  });

  it('Skip closes the tour, and the last step offers where to go next', async () => {
    await create(false);
    startButton().click();
    await settle();
    button('Skip').click();
    await settle();
    expect(card()).toBeNull();

    startButton().click();
    await settle();
    const items = Array.from(card()!.querySelectorAll('details li button')) as HTMLButtonElement[];
    items[items.length - 1].click();
    await settle();
    expect(card()!.textContent).toContain('toy grammar');
    expect(button('Finish')).toBeTruthy();
    button('Training').click();
    await settle();
    expect(card()).toBeNull();
    expect(el.querySelector('#tab-training')!.getAttribute('aria-selected')).toBe('true');
    expect(api.generateRequests).toEqual([]);
  });

  it('starts by itself on a first visit and not again afterwards', async () => {
    await create(true);
    expect(card()).not.toBeNull();
    escape();
    await settle();
    expect(seen.has(TOUR_SEEN_KEY)).toBeTrue();
    // A second visit with the stored key.
    const stored = new Map(seen);
    await create(true, stored);
    expect(card()).toBeNull();
  });

  it('shows why the tour cannot start and leaves the app usable', async () => {
    await create(false);
    api.forwardError = 'No trace today.';
    startButton().click();
    await settle();
    expect(card()).toBeNull();
    expect(el.querySelector('.tour-error')!.textContent).toContain('No trace today.');
    expect(el.querySelector('app-pipeline')).not.toBeNull();
  });
});
