import { ComponentFixture, TestBed } from '@angular/core/testing';
import { ApiService } from '../api/api.service';
import { ModelStore } from '../state/model.store';
import { StubApi } from '../testing/stub-api';
import { Context } from './context';

describe('Context', () => {
  let fixture: ComponentFixture<Context>;
  let store: ModelStore;
  let el: HTMLElement;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [Context],
      providers: [{ provide: ApiService, useValue: new StubApi() }],
    }).compileComponents();
    store = TestBed.inject(ModelStore);
    await store.load();
    fixture = TestBed.createComponent(Context);
    el = fixture.nativeElement;
    fixture.detectChanges();
  });

  it('shows the text field and one button per token', () => {
    expect(el.querySelector('input')).not.toBeNull();
    expect(el.querySelectorAll('button.token').length).toBe(store.forward()!.tokens.length);
  });

  it('selects the token position and marks it pressed', () => {
    (el.querySelectorAll('button.token')[1] as HTMLButtonElement).click();
    fixture.detectChanges();
    expect(store.position()).toBe(1);
    expect(el.querySelectorAll('button.token')[1].getAttribute('aria-pressed')).toBe('true');
  });
  it('distinguishes repeated positions, vocabulary IDs and a visible space', () => {
    store.forward.set({ ...store.forward()!, tokens: [0, 0, 2], tokenTexts: ['a', 'a', ' '] });
    fixture.detectChanges();
    const chips = el.querySelectorAll<HTMLButtonElement>('button.token');
    expect(chips[0].querySelector('.token-pos')!.textContent).toBe('Pos 0');
    expect(chips[1].querySelector('.token-pos')!.textContent).toBe('Pos 1');
    expect(chips[0].querySelector('.token-id')!.textContent).toBe('ID 0');
    expect(chips[1].querySelector('.token-id')!.textContent).toBe('ID 0');
    expect(chips[2].querySelector('.token-char')!.textContent).toBe('\u2423');
    expect(chips[2].getAttribute('aria-label')).toBe('Position 2, token ID 2, character space');
    chips[1].click();
    fixture.detectChanges();
    expect(store.position()).toBe(1);
    expect(chips[1].getAttribute('aria-pressed')).toBe('true');
    expect(chips[0].getAttribute('aria-pressed')).toBe('false');
  });

});
