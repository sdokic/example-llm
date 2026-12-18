import { ComponentFixture, TestBed } from '@angular/core/testing';
import { ApiService } from '../api/api.service';
import { ModelStore } from '../state/model.store';
import { MODEL } from '../testing/fixtures';
import { StubApi } from '../testing/stub-api';
import { AttentionArcs } from './attention-arcs';

describe('AttentionArcs', () => {
  let fixture: ComponentFixture<AttentionArcs>;
  let store: ModelStore;
  let el: HTMLElement;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [AttentionArcs],
      providers: [{ provide: ApiService, useValue: new StubApi() }],
    }).compileComponents();
    store = TestBed.inject(ModelStore);
    await store.load();
    store.selectPosition(1);
    fixture = TestBed.createComponent(AttentionArcs);
    el = fixture.nativeElement;
    fixture.detectChanges();
  });

  const node = (p: number) => el.querySelector<SVGGElement>(`[data-position="${p}"]`)!;

  it('draws one diagram per head with the traced weights, names and a summary', () => {
    expect(el.querySelectorAll('svg').length).toBe(MODEL.config.heads);
    expect(el.querySelectorAll('path.arc').length).toBe(2);
    const printed = Array.from(el.querySelectorAll('text.weight')).map((t) => t.textContent!.trim());
    expect(printed).toEqual(['0.250', '0.750']);
    expect(node(0).getAttribute('aria-label')).toContain('weight 0.250');
    expect(node(1).getAttribute('aria-pressed')).toBe('true');
    expect(el.querySelector('[data-testid="arc-summary"]')!.textContent).toContain('strongest at');
  });

  it('selects the reading position by click and keyboard', () => {
    node(0).dispatchEvent(new MouseEvent('click'));
    fixture.detectChanges();
    expect(store.position()).toBe(0);
    expect(el.querySelectorAll('path.arc').length).toBe(1);
    expect(node(1).classList).toContain('later');
    expect(node(1).getAttribute('aria-label')).toContain('cannot be looked at');
    for (const [key, position] of [['Enter', 1], [' ', 0]] as const) {
      node(position).dispatchEvent(new KeyboardEvent('keydown', { key }));
      expect(store.position()).toBe(position);
    }
  });

  it('hides the arcs of a switched-off head', () => {
    store.modifications.set([{ kind: 'ablateHead', head: 0 }]);
    fixture.detectChanges();
    expect(el.querySelector('svg')).toBeNull();
    expect(el.textContent).toContain('switched off');
  });
});
