import { ComponentFixture, TestBed } from '@angular/core/testing';
import { ApiService } from '../api/api.service';
import { ModelStore } from '../state/model.store';
import { StubApi } from '../testing/stub-api';
import { Generate } from './generate';

describe('Generate', () => {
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
  const text = () => el.querySelector('.generated')?.textContent?.replace(/\s+/g, '') ?? '';

  it('sends the settings and appends each token', async () => {
    button('Generate').click();
    await fixture.whenStable();
    fixture.detectChanges();
    expect(api.generateRequests[0]).toEqual({ prompt: 'hello.', temperature: 1, seed: 1, steps: 16 });
    expect(text()).toBe('hello.xy');
  });

  it('gives the same text for the same settings and seed', async () => {
    button('Generate').click();
    await fixture.whenStable();
    fixture.detectChanges();
    const first = text();
    button('Generate').click();
    await fixture.whenStable();
    fixture.detectChanges();
    expect(text()).toBe(first);
    expect(api.generateRequests[1]).toEqual(api.generateRequests[0]);
  });

  it('shows the server error', async () => {
    api.generateError = new Error('Steps must be between 1 and 64.');
    button('Generate').click();
    await fixture.whenStable();
    fixture.detectChanges();
    expect(el.querySelector('.alert-danger')?.textContent).toContain('Steps must be between 1 and 64.');
  });

  it('cancels a running generation and keeps what has arrived', async () => {
    let release!: () => void;
    api.gate = new Promise<void>((r) => (release = r));
    button('Generate').click();
    await Promise.resolve();
    await new Promise((r) => setTimeout(r));
    fixture.detectChanges();
    expect(button('Cancel').disabled).toBeFalse();
    button('Cancel').click();
    release();
    await fixture.whenStable();
    await new Promise((r) => setTimeout(r));
    fixture.detectChanges();
    expect(button('Cancel').disabled).toBeTrue();
    expect(el.querySelector('.alert-danger')).toBeNull(); // cancelling is not an error
    expect(text()).toBe('hello.x');
  });
});
