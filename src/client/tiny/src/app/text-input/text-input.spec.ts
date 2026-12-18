import { ComponentFixture, TestBed } from '@angular/core/testing';
import { ApiService } from '../api/api.service';
import { ModelStore } from '../state/model.store';
import { StubApi } from '../testing/stub-api';
import { TextInput } from './text-input';

describe('TextInput', () => {
  let fixture: ComponentFixture<TextInput>;
  let api: StubApi;
  let el: HTMLElement;

  beforeEach(async () => {
    api = new StubApi();
    await TestBed.configureTestingModule({
      imports: [TextInput],
      providers: [{ provide: ApiService, useValue: api }],
    }).compileComponents();
    await TestBed.inject(ModelStore).load();
    fixture = TestBed.createComponent(TextInput);
    el = fixture.nativeElement;
    fixture.detectChanges();
  });

  const input = () => el.querySelector('input') as HTMLInputElement;

  it('limits the length to the context length from the model', () => {
    expect(input().maxLength).toBe(4);
    expect(el.textContent).toContain('Up to 4 characters');
  });

  it('lists the allowed characters from the vocabulary', () => {
    expect(el.textContent).toContain('a b');
  });

  it('shows the server message and marks the field invalid', async () => {
    api.forwardError = 'Character X is not allowed.';
    input().value = 'X';
    input().dispatchEvent(new Event('input'));
    await fixture.whenStable();
    fixture.detectChanges();
    expect(el.querySelector('.invalid-feedback')?.textContent).toContain('Character X is not allowed.');
    expect(input().getAttribute('aria-invalid')).toBe('true');
  });
});
