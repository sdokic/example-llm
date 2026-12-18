import { TestBed } from '@angular/core/testing';
import { ApiService } from '../api/api.service';
import { ModelStore } from '../state/model.store';
import { MODEL } from '../testing/fixtures';
import { StubApi } from '../testing/stub-api';
import { ParamMap } from './param-map';

describe('ParamMap', () => {
  it('shows counts and total from the model, and a canvas', async () => {
    await TestBed.configureTestingModule({
      imports: [ParamMap],
      providers: [{ provide: ApiService, useValue: new StubApi() }],
    }).compileComponents();
    const store = TestBed.inject(ModelStore);
    await store.load();
    const fixture = TestBed.createComponent(ParamMap);
    fixture.detectChanges();
    await fixture.whenStable();
    const el = fixture.nativeElement as HTMLElement;
    expect(el.querySelector('canvas')).not.toBeNull();
    expect(el.textContent).toContain(`${MODEL.totalParameters} parameters`);
    const counts = Array.from(el.querySelectorAll('[data-testid=counts] tbody tr')).map((r) => r.textContent);
    expect(counts.length).toBe(MODEL.parameters.length);
    expect(el.querySelector('tfoot')?.textContent).toContain(String(MODEL.totalParameters));
    expect(store.flat()!.values.length).toBe(MODEL.totalParameters);
  });

  it('marks tensors that an experiment edits in the table, and passes a clicked cell to the weight editor', async () => {
    await TestBed.configureTestingModule({
      imports: [ParamMap],
      providers: [{ provide: ApiService, useValue: new StubApi() }],
    }).compileComponents();
    const store = TestBed.inject(ModelStore);
    await store.load();
    await store.addModification({ kind: 'editWeight', tensor: 'tok_emb', index: 2, value: 1 });
    const fixture = TestBed.createComponent(ParamMap);
    fixture.detectChanges();
    const rows = Array.from(fixture.nativeElement.querySelectorAll('[data-testid=counts] tbody tr')) as HTMLElement[];
    expect(rows[0].textContent).toContain('1 edited');
    expect(rows[1].textContent).not.toContain('edited');

    const canvas = fixture.nativeElement.querySelector('canvas') as HTMLCanvasElement;
    const rect = canvas.getBoundingClientRect();
    canvas.dispatchEvent(new MouseEvent('click', { clientX: rect.left + 3, clientY: rect.top + 17 }));
    expect(store.editTarget()).toEqual({ tensor: 'tok_emb', index: 0 });
  });

  it('shares one selection between the canvas, the numeric rows and the weight editor target', async () => {
    await TestBed.configureTestingModule({
      imports: [ParamMap],
      providers: [{ provide: ApiService, useValue: new StubApi() }],
    }).compileComponents();
    const store = TestBed.inject(ModelStore);
    await store.load();
    const fixture = TestBed.createComponent(ParamMap);
    fixture.detectChanges();
    const el = fixture.nativeElement as HTMLElement;
    const before = store.modifications().length;

    (el.querySelector('[data-testid=param-values] tbody button') as HTMLButtonElement).click();
    fixture.detectChanges();
    expect(store.editTarget()).toEqual({ tensor: 'tok_emb', index: 0 });
    expect(el.querySelector('[data-testid=map-pick]')!.textContent).toContain('tok_emb[ 0 ]');
    expect(el.querySelector('tr.table-active')).not.toBeNull();

    const canvas = el.querySelector('canvas') as HTMLCanvasElement;
    canvas.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', cancelable: true }));
    expect(store.editTarget()).toEqual({ tensor: 'tok_emb', index: 0 });
    canvas.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', cancelable: true }));
    expect(store.editTarget()).toEqual({ tensor: 'tok_emb', index: 1 });
    expect(store.modifications().length).toBe(before);
  });

  it('drops a selection whose tensor no longer exists and says so', async () => {
    await TestBed.configureTestingModule({
      imports: [ParamMap],
      providers: [{ provide: ApiService, useValue: new StubApi() }],
    }).compileComponents();
    const store = TestBed.inject(ModelStore);
    await store.load();
    store.editTarget.set({ tensor: 'gone', index: 3 });
    const fixture = TestBed.createComponent(ParamMap);
    fixture.detectChanges();
    await fixture.whenStable();
    fixture.detectChanges();
    expect(store.editTarget()).toBeNull();
    expect(fixture.nativeElement.querySelector('[data-testid=map-pick]').textContent).toContain('no longer exists');
  });

  it('shows the values of a selected tensor in the table', async () => {
    await TestBed.configureTestingModule({
      imports: [ParamMap],
      providers: [{ provide: ApiService, useValue: new StubApi() }],
    }).compileComponents();
    const store = TestBed.inject(ModelStore);
    await store.load();
    const fixture = TestBed.createComponent(ParamMap);
    fixture.detectChanges();
    (fixture.nativeElement.querySelector('[data-testid=counts] tbody button') as HTMLButtonElement).click();
    fixture.detectChanges();
    expect(store.selectedTensor()).toBe('tok_emb');
    expect(fixture.nativeElement.textContent).toContain('0.100');
  });
});
