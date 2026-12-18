import { ComponentFixture, TestBed } from '@angular/core/testing';
import { ApiService } from './api/api.service';
import { TrainingService } from './api/training.service';
import { StubTraining } from './testing/stub-training';
import { TrainingStore } from './training/training.store';
import { BackpropStore } from './backprop/backprop.store';
import { App } from './app';
import { ModelStore } from './state/model.store';
import { STAGES } from './stages';
import { FORWARD, MODEL } from './testing/fixtures';
import { StubApi } from './testing/stub-api';
import { TOUR_AUTO_START } from './tour/tour.service';

describe('App', () => {
  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [App],
      providers: [{ provide: ApiService, useValue: new StubApi() }, { provide: TOUR_AUTO_START, useValue: false }],
    }).compileComponents();
  });

  it('gives an open pipeline calculation the full workspace width', async () => {
    const fixture = TestBed.createComponent(App);
    const store = TestBed.inject(ModelStore);
    await store.load();
    store.selectStage(STAGES.findIndex(s => s.id === 'embeddings'));
    fixture.detectChanges();
    const column = fixture.nativeElement.querySelector('[data-testid="pipeline-column"]') as HTMLElement;
    expect(column.classList.contains('col-lg-6')).toBeTrue();
    column.querySelector<HTMLButtonElement>('button.cell')!.click();
    fixture.detectChanges();
    await fixture.whenStable();
    fixture.detectChanges();
    expect(column.classList.contains('col-lg-6')).toBeFalse();
    Array.from(column.querySelectorAll('button')).find(b => b.textContent?.trim() === 'Close')!.click();
    fixture.detectChanges();
    expect(column.classList.contains('col-lg-6')).toBeTrue();
  });

  it('shows the Q, K, V card in its own row on the Attention stage only', async () => {
    const fixture = TestBed.createComponent(App);
    const store = TestBed.inject(ModelStore);
    await store.load();
    fixture.detectChanges();
    const column = () => fixture.nativeElement.querySelector('[data-testid="pipeline-column"]') as HTMLElement;
    const qkvRow = () => fixture.nativeElement.querySelector('[data-testid="qkv-row"]');
    expect(qkvRow()).toBeNull();
    store.selectStage(STAGES.findIndex((s) => s.id === 'attention'));
    fixture.detectChanges();
    expect(column().classList).toContain('col-lg-6');
    expect(qkvRow()).not.toBeNull();
  });

  it('hides the attention heatmaps and the parameter map on the Flow Graph stage', async () => {
    const fixture = TestBed.createComponent(App);
    const store = TestBed.inject(ModelStore);
    await store.load();
    fixture.detectChanges();
    const hidden = (id: string) =>
      (fixture.nativeElement.querySelector(`[data-testid="${id}"]`) as HTMLElement).closest('[hidden]') !== null;
    expect(hidden('attention-details')).toBeFalse();
    expect(hidden('map-details')).toBeFalse();
    store.selectStage(STAGES.findIndex((s) => s.id === 'final'));
    fixture.detectChanges();
    expect(hidden('attention-details')).toBeTrue();
    expect(hidden('map-details')).toBeTrue();
  });

  it('shows the feed-forward card on its stage only', async () => {
    const fixture = TestBed.createComponent(App);
    const store = TestBed.inject(ModelStore);
    await store.load();
    store.setText('ab');
    store.forward.set(FORWARD);
    fixture.detectChanges();
    const row = () => fixture.nativeElement.querySelector('[data-testid="ffn-row"]');
    expect(row()).toBeNull();
    store.selectStage(STAGES.findIndex((s) => s.id === 'ffn'));
    fixture.detectChanges();
    expect(row()).not.toBeNull();
  });

  it('shows the final norm and logits card on its stage only', async () => {
    const fixture = TestBed.createComponent(App);
    const store = TestBed.inject(ModelStore);
    await store.load();
    store.setText('ab');
    store.forward.set(FORWARD);
    fixture.detectChanges();
    const row = () => fixture.nativeElement.querySelector('[data-testid="logits-row"]');
    expect(row()).toBeNull();
    store.selectStage(STAGES.findIndex((s) => s.id === 'logits'));
    fixture.detectChanges();
    expect(row()).not.toBeNull();
    expect(fixture.nativeElement.querySelector('[data-testid="ln3-row"]')).toBeNull();
    store.selectStage(STAGES.findIndex((s) => s.id === 'ln3'));
    fixture.detectChanges();
    expect(row()).toBeNull();
    expect(fixture.nativeElement.querySelector('[data-testid="ln3-row"]')).not.toBeNull();
  });

  it('lists LayerNorm 3 and Logits as separate stages after Residual 2', () => {
    const ids = STAGES.map((s) => s.id);
    expect(ids.slice(ids.indexOf('resid2'))).toEqual(['resid2', 'ln3', 'logits', 'probabilities', 'final']);
    expect(STAGES.find((s) => s.id === 'ln3')!.trace).toEqual(['block0.resid2', 'ln_f']);
    expect(STAGES.find((s) => s.id === 'logits')!.trace).toEqual(['ln_f', 'logits']);
  });

  it('renders the title', () => {
    const fixture = TestBed.createComponent(App);
    fixture.detectChanges();
    expect(fixture.nativeElement.querySelector('h1')?.textContent).toContain('Tiny LLM');
  });

  it('hides the model description until the info button is pressed', async () => {
    const fixture = TestBed.createComponent(App);
    await TestBed.inject(ModelStore).load();
    fixture.detectChanges();
    const button = fixture.nativeElement.querySelector('[data-testid="info-toggle"]') as HTMLButtonElement;
    const info = fixture.nativeElement.querySelector('#model-info') as HTMLElement;
    expect(info.hidden).toBeTrue();
    expect(button.getAttribute('aria-expanded')).toBe('false');

    button.click();
    fixture.detectChanges();
    expect(info.hidden).toBeFalse();
    expect(button.getAttribute('aria-expanded')).toBe('true');

    button.click();
    fixture.detectChanges();
    expect(info.hidden).toBeTrue();
  });

  it('shows the toy-model banner with the text from the API', async () => {
    const fixture = TestBed.createComponent(App);
    await TestBed.inject(ModelStore).load();
    fixture.detectChanges();
    const banner = fixture.nativeElement.querySelector('.alert-warning') as HTMLElement;
    expect(banner.textContent).toContain('Toy model');
    expect(banner.textContent).not.toContain('ntrained');
    expect(banner.textContent).toContain(MODEL.weightsNote);
  });

  it('shows an error state with a retry button when the API is unreachable', async () => {
    const api = TestBed.inject(ApiService) as unknown as StubApi;
    spyOn(api, 'getModel').and.returnValue(
      new (await import('rxjs')).Observable((s) => s.error(new Error('The API is not reachable.'))),
    );
    const fixture = TestBed.createComponent(App);
    await fixture.whenStable();
    await TestBed.inject(ModelStore).load();
    fixture.detectChanges();
    const alert = fixture.nativeElement.querySelector('.alert-danger') as HTMLElement;
    expect(alert.textContent).toContain('not reachable');
    expect(alert.querySelector('button')).not.toBeNull();
    expect(fixture.nativeElement.querySelector('app-pipeline')).toBeNull();
  });

  describe('workspaces', () => {
    let fixture: ComponentFixture<App>;
    let el: HTMLElement;
    const tab = (id: string) => el.querySelector('#tab-' + id) as HTMLButtonElement;
    const panel = (id: string) => el.querySelector('#panel-' + id) as HTMLElement | null;
    const update = async () => {
      fixture.detectChanges();
      await fixture.whenStable();
      fixture.detectChanges();
    };
    const key = (target: HTMLElement, k: string) =>
      target.dispatchEvent(new KeyboardEvent('keydown', { key: k, bubbles: true, cancelable: true }));
    const panelButton = (id: string, text: string) =>
      Array.from(el.querySelectorAll(`#panel-${id} button`)).find(
        (b) => b.textContent?.trim() === text,
      ) as HTMLButtonElement;

    beforeEach(async () => {
      TestBed.resetTestingModule();
      await TestBed.configureTestingModule({
        imports: [App],
        providers: [
          { provide: ApiService, useValue: new StubApi() },
          { provide: TOUR_AUTO_START, useValue: false },
          { provide: TrainingService, useValue: new StubTraining() },
        ],
      }).compileComponents();
      fixture = TestBed.createComponent(App);
      el = fixture.nativeElement;
      document.body.appendChild(el);
      await update();
    });

    afterEach(() => el.remove());

    it('has four tabs, Explore selected, and only its panel visible', () => {
      const tabs = Array.from(el.querySelectorAll('[role=tab]'));
      expect(tabs.map((t) => t.textContent?.trim().split(/\s/)[0])).toEqual(['Explore', 'Experiments', 'Training', 'Backprop']);
      expect(tabs.filter((t) => t.getAttribute('aria-selected') === 'true').length).toBe(1);
      expect(tab('explore').getAttribute('aria-controls')).toBe('panel-explore');
      expect(panel('explore')!.hidden).toBeFalse();
      expect(panel('experiments')).toBeNull();
      expect(panel('training')).toBeNull();
      expect(panel('backprop')).toBeNull();
      expect(tab('backprop').getAttribute('aria-controls')).toBe('panel-backprop');
      expect(tab('experiments').tabIndex).toBe(-1);
    });

    it('keeps the toy-model banner visible in every workspace', async () => {
      tab('training').click();
      await update();
      expect(el.querySelector('.alert-warning')).not.toBeNull();
    });

    it('moves between tabs with arrow, Home and End keys and keeps focus on the tab', async () => {
      key(tab('explore'), 'ArrowRight');
      await update();
      expect(tab('experiments').getAttribute('aria-selected')).toBe('true');
      expect(document.activeElement).toBe(tab('experiments'));
      key(tab('experiments'), 'End');
      await update();
      expect(tab('backprop').getAttribute('aria-selected')).toBe('true');
      expect(document.activeElement).toBe(tab('backprop'));
      key(tab('backprop'), 'ArrowRight');
      await update();
      expect(tab('explore').getAttribute('aria-selected')).toBe('true');
      key(tab('explore'), 'ArrowLeft');
      await update();
      expect(tab('backprop').getAttribute('aria-selected')).toBe('true');
      key(tab('backprop'), 'ArrowLeft');
      await update();
      expect(tab('training').getAttribute('aria-selected')).toBe('true');
      key(tab('training'), 'Home');
      await update();
      expect(tab('explore').getAttribute('aria-selected')).toBe('true');
    });

    it('hides inactive panels and keeps visited ones mounted', async () => {
      tab('experiments').click();
      await update();
      expect(panel('experiments')!.hidden).toBeFalse();
      expect(panel('explore')!.hidden).toBeTrue();
      tab('explore').click();
      await update();
      expect(panel('experiments')!.hidden).toBeTrue();
      expect(el.querySelector('app-experiments')).not.toBeNull();
    });

    it('shares one prompt context and one parameter map, hidden in Training', async () => {
      const store = TestBed.inject(ModelStore);
      store.selectPosition(1);
      const context = el.querySelector('.workspace-context') as HTMLElement;
      tab('experiments').click();
      await update();
      expect(context.hidden).toBeFalse();
      tab('training').click();
      await update();
      expect(context.hidden).toBeTrue();
      expect(el.querySelectorAll('app-context').length).toBe(1);
      expect(el.querySelectorAll('app-param-map').length).toBe(1);
      expect(store.position()).toBe(1);
    });

    it('creates the Backprop panel on first visit, keeps its state across tabs and hides the shared prompt there', async () => {
      const api = TestBed.inject(ApiService) as unknown as StubApi;
      const context = el.querySelector('.workspace-context') as HTMLElement;
      tab('backprop').click();
      await update();
      expect(panel('backprop')!.hidden).toBeFalse();
      expect(el.querySelector('app-backprop')).not.toBeNull();
      expect(context.hidden).toBeTrue();
      expect(api.backwardRequests.length).toBe(1);
      const store = TestBed.inject(BackpropStore);
      store.selectPosition(1);
      tab('explore').click();
      await update();
      expect(panel('backprop')!.hidden).toBeTrue();
      expect(context.hidden).toBeFalse();
      tab('backprop').click();
      await update();
      expect(store.position()).toBe(1);
      expect(api.backwardRequests.length).toBe(1);
    });

    it('does not reload the model or request forward passes when switching tabs', async () => {
      const api = TestBed.inject(ApiService) as unknown as StubApi;
      const model = spyOn(api, 'getModel').and.callThrough();
      const forward = spyOn(api, 'forward').and.callThrough();
      for (const id of ['experiments', 'training', 'backprop', 'explore']) {
        tab(id).click();
        await update();
      }
      expect(model).not.toHaveBeenCalled();
      expect(forward).not.toHaveBeenCalled();
    });

    it('starts the advanced panels collapsed', () => {
      expect((el.querySelector('[data-testid=attention-details]') as HTMLDetailsElement).open).toBeFalse();
      expect((el.querySelector('[data-testid=map-details]') as HTMLDetailsElement).open).toBeFalse();
    });

    it('opens the attention section when either projection row is clicked', async () => {
      const store = TestBed.inject(ModelStore);
      store.selectStage(STAGES.findIndex((s) => s.id === 'attention'));
      const fwd = store.forward()!;
      store.forward.set({ ...fwd, trace: [...fwd.trace,
        { name: 'block0.attn.concat', shape: [2, 2], values: [1, 2, 3, 4] },
        { name: 'block0.attn.out', shape: [2, 2], values: [5, 6, 7, 8] }] });
      await update();
      const details = el.querySelector('[data-testid=attention-details]') as HTMLDetailsElement;
      for (const tensor of ['block0.attn.concat', 'block0.attn.out']) {
        details.open = false;
        el.querySelector<HTMLButtonElement>(`[data-projection-source="${tensor}"] button[data-index="0"]`)!.click();
        await update();
        expect(details.open).withContext(tensor).toBeTrue();
      }
    });

    it('opens the attention heatmaps when the Attention stage is clicked', async () => {
      const details = el.querySelector('[data-testid=attention-details]') as HTMLDetailsElement;
      const stage = Array.from(el.querySelectorAll('app-pipeline button')).find(
        (b) => b.textContent?.trim() === 'Attention',
      ) as HTMLButtonElement;
      stage.click();
      await update();
      expect(details.open).toBeTrue();

      for (const name of ['Back', 'Next']) {
        // Move to the neighbour that this button leaves from, then step onto Attention.
        TestBed.inject(ModelStore).stepStage(name === 'Back' ? 1 : -1);
        details.open = false;
        await update();
        (Array.from(el.querySelectorAll('app-pipeline button')).find(
          (b) => b.textContent?.trim() === name,
        ) as HTMLButtonElement).click();
        await update();
        expect(details.open).withContext(name).toBeTrue();
      }
    });

    it('keeps a training run going across tabs and shows it in the navigation', async () => {
      const service = TestBed.inject(TrainingService) as unknown as StubTraining;
      tab('training').click();
      await update();
      panelButton('training', 'Start').click();
      await update();
      expect(TestBed.inject(TrainingStore).running()).toBeTrue();
      tab('explore').click();
      await update();
      expect(tab('training').querySelector('[data-testid=training-running]')).not.toBeNull();
      tab('training').click();
      await update();
      expect(service.subscriptions).toBe(1);
      expect(service.open).toBe(1);
      expect(panelButton('training', 'Stop').disabled).toBeFalse();
    });

    it('fills the weight editor from a parameter-map pick and confirms it', async () => {
      const store = TestBed.inject(ModelStore);
      tab('experiments').click();
      await update();
      store.editTarget.set({ tensor: 'tok_emb', index: 2 });
      await update();
      expect((el.querySelector('#exp-tensor') as HTMLSelectElement).value).toBe('tok_emb');
      expect((el.querySelector('#exp-index') as HTMLInputElement).value).toBe('2');
      expect(el.querySelector('[data-testid=picked]')!.textContent).toContain('tok_emb[ 2 ]');
      expect(el.querySelector('[data-testid=map-pick]')!.textContent).toContain('tok_emb[ 2 ]');
    });

    it('goes from the map to the weight editor with a focus move', async () => {
      const store = TestBed.inject(ModelStore);
      store.editTarget.set({ tensor: 'tok_emb', index: 1 });
      tab('experiments').click();
      await update();
      (Array.from(el.querySelectorAll('[data-testid=map-pick] button'))[0] as HTMLButtonElement).click();
      await new Promise((r) => setTimeout(r, 10));
      expect(document.activeElement?.id).toBe('exp-value');
    });
  });
});
