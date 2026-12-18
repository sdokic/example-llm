import { ComponentFixture, TestBed } from '@angular/core/testing';
import { Router, provideRouter } from '@angular/router';
import { StoriesApi } from './api/stories-api.service';
import { App } from './app';
import { routes } from './app.routes';
import { THEME_KEY } from './shell/theme.service';
import { API_ADDRESS, START_API_COMMAND } from './state/model.store';
import { ApiUnreachableError } from './api/stories-api.service';
import { STATUS_MISSING, StubApi, streamOf } from './testing/fixtures';

const el = (f: ComponentFixture<unknown>) => f.nativeElement as HTMLElement;
const q = (f: ComponentFixture<unknown>, sel: string) => el(f).querySelector(sel) as HTMLElement | null;

async function start(configure?: (api: StubApi) => void): Promise<{ f: ComponentFixture<App>; api: StubApi }> {
  const api = new StubApi();
  configure?.(api);
  TestBed.configureTestingModule({
    providers: [{ provide: StoriesApi, useValue: api }, provideRouter(routes)],
  });
  const f = TestBed.createComponent(App);
  await TestBed.inject(Router).navigateByUrl('/write');
  f.detectChanges();
  await f.whenStable();
  f.detectChanges();
  await f.whenStable();
  f.detectChanges();
  return { f, api };
}

const count = (f: ComponentFixture<unknown>) =>
  q(f, '[data-testid=prompt-count]')?.textContent?.replace(/\s+/g, ' ').trim();

function type(f: ComponentFixture<unknown>, id: string, value: string): void {
  const input = q(f, '#' + id) as HTMLInputElement;
  input.value = value;
  input.dispatchEvent(new Event('input'));
  f.detectChanges();
}

describe('App shell', () => {
  beforeEach(() => localStorage.removeItem(THEME_KEY));
  afterEach(() => localStorage.removeItem(THEME_KEY));

  it('shows the name, the model summary and a navigation list with only Write', async () => {
    const { f } = await start();
    expect(q(f, 'h1')?.textContent).toContain('Tiny stories model');
    expect(q(f, '[data-testid=summary]')?.textContent).toContain('4 blocks, d_model 128, 1,331,968 parameters');
    const links = Array.from(el(f).querySelectorAll('nav a')).map((a) => a.textContent?.trim());
    expect(links).toEqual(['Write', 'Tokens', 'Next token', 'Training', 'Attention']);
  });

  it('switches the theme on the html element and remembers it', async () => {
    const { f } = await start();
    const before = document.documentElement.getAttribute('data-bs-theme');
    (q(f, '[data-testid=theme-toggle]') as HTMLButtonElement).click();
    f.detectChanges();
    const after = document.documentElement.getAttribute('data-bs-theme');
    expect(after).not.toBe(before);
    expect(localStorage.getItem(THEME_KEY)).toBe(after!);
  });

  it('always shows the first notice and can collapse the others', async () => {
    const { f } = await start();
    expect(q(f, '.notice-first')?.textContent).toContain('not a chatbot');
    expect(el(f).querySelectorAll('#more-notices li').length).toBe(2);
    (q(f, 'app-notices button') as HTMLButtonElement).click();
    f.detectChanges();
    expect(q(f, '#more-notices')).toBeNull();
    expect(q(f, '.notice-first')).not.toBeNull();
  });

  it('names the address and the command when the API cannot be reached, disables the controls and retries', async () => {
    const { f, api } = await start((a) => (a.statusResult = new ApiUnreachableError('down')));
    const text = el(f).textContent!;
    expect(text).toContain(API_ADDRESS);
    expect(text).toContain(START_API_COMMAND);
    expect((q(f, '[data-testid=write]') as HTMLButtonElement).disabled).toBeTrue();
    expect((q(f, '#prompt') as HTMLTextAreaElement).disabled).toBeTrue();

    api.statusResult = { available: true, problems: [], howToFix: [] };
    (Array.from(el(f).querySelectorAll('button')).find((b) => b.textContent?.trim() === 'Retry') as HTMLButtonElement).click();
    await f.whenStable();
    f.detectChanges();
    expect(q(f, '[data-testid=summary]')?.textContent).toContain('parameters');
    expect((q(f, '#prompt') as HTMLTextAreaElement).disabled).toBeFalse();
  });

  it('lists the problems and the fix commands when the API has no model, with the controls disabled but present', async () => {
    const { f } = await start((a) => (a.statusResult = STATUS_MISSING));
    const text = el(f).textContent!;
    expect(text).toContain('The weights file is missing.');
    expect(text).toContain('Llm.Stories.Trainer -- train');
    expect(q(f, '#temperature')).not.toBeNull();
    expect((q(f, '[data-testid=write]') as HTMLButtonElement).disabled).toBeTrue();
  });
});

describe('Write screen', () => {
  beforeEach(() => localStorage.removeItem(THEME_KEY));

  it('fills the form from the API defaults and shows a character counter', async () => {
    const { f } = await start();
    expect((q(f, '#temperature') as HTMLInputElement).value).toBe('0.8');
    expect((q(f, '#maxTokens') as HTMLInputElement).value).toBe('200');
    expect(count(f)).toContain('0 / 2,000');
    type(f, 'prompt', 'Hello');
    expect(count(f)).toContain('5 / 2,000');
  });

  it('labels every field and shows top-k 0 as no limit', async () => {
    const { f } = await start();
    for (const id of ['prompt', 'temperature', 'topK', 'seed', 'maxTokens']) {
      expect(q(f, `label[for=${id}]`)).not.toBeNull();
    }
    type(f, 'topK', '0');
    expect(q(f, '[data-testid=top-k-no-limit]')?.textContent).toContain('no limit');
  });

  it('reports an invalid value next to its field and disables Write until it is fixed', async () => {
    const { f } = await start();
    type(f, 'temperature', '5');
    expect(q(f, '[data-testid=error-temperature]')?.textContent).toContain('at most 2');
    expect(q(f, '#temperature')?.getAttribute('aria-invalid')).toBe('true');
    expect((q(f, '[data-testid=write]') as HTMLButtonElement).disabled).toBeTrue();
    type(f, 'temperature', '0.5');
    expect(q(f, '[data-testid=error-temperature]')).toBeNull();
    expect((q(f, '[data-testid=write]') as HTMLButtonElement).disabled).toBeFalse();
  });

  it('puts an example prompt into the box', async () => {
    const { f } = await start();
    const button = Array.from(el(f).querySelectorAll('[aria-label="Example prompts"] button'))[0] as HTMLButtonElement;
    button.click();
    f.detectChanges();
    expect((q(f, '#prompt') as HTMLTextAreaElement).value).toBe('Once upon a time, a little dog');
  });

  it('writes the story, labels prompt and model text and announces the end once', async () => {
    const { f, api } = await start((a) => (a.events = streamOf([' named', ' Max', '.\nThe end.'], 'endOfStory')));
    type(f, 'prompt', 'A little dog');
    (q(f, '[data-testid=write]') as HTMLButtonElement).click();
    await f.whenStable();
    f.detectChanges();
    expect(api.requests.length).toBe(1);
    expect(q(f, '[data-testid=prompt-text]')?.textContent).toBe('A little dog');
    expect(q(f, '[data-testid=story-text]')?.textContent).toBe(' named Max.\nThe end.');
    expect(el(f).textContent).toContain('Your start');
    expect(el(f).textContent).toContain('Model');
    expect(q(f, '[data-testid=terminal-message]')?.textContent).toContain('The model ended the story after 3 tokens');
    expect(q(f, '[data-testid=announcement]')?.textContent).toContain('Story finished: 3 tokens, the model ended the story.');
    expect(q(f, '.story-scroll')?.getAttribute('aria-live')).toBe('off');
    expect(q(f, '[data-testid=stop]')).toBeNull();
  });

  it('says the token limit was reached and offers Use as prompt', async () => {
    const { f } = await start((a) => (a.events = streamOf([' a'], 'length')));
    type(f, 'prompt', 'Once');
    (q(f, '[data-testid=write]') as HTMLButtonElement).click();
    await f.whenStable();
    f.detectChanges();
    expect(q(f, '[data-testid=terminal-message]')?.textContent).toContain('token limit was reached');
    (q(f, '[data-testid=use-as-prompt]') as HTMLButtonElement).click();
    f.detectChanges();
    expect((q(f, '#prompt') as HTMLTextAreaElement).value).toBe('Once a');
  });

  it('shows the Stop button while writing and the stopped message after', async () => {
    let release!: () => void;
    const { f } = await start((a) => {
      a.events = streamOf(['a', 'b']);
      a.holdAfterFirstStep = new Promise<void>((r) => (release = r));
    });
    type(f, 'prompt', 'x');
    (q(f, '[data-testid=write]') as HTMLButtonElement).click();
    await new Promise((r) => setTimeout(r));
    f.detectChanges();
    expect(q(f, '[role=progressbar]')).not.toBeNull();
    (q(f, '[data-testid=stop]') as HTMLButtonElement).click();
    release();
    await f.whenStable();
    await new Promise((r) => setTimeout(r));
    f.detectChanges();
    expect(q(f, '[data-testid=terminal-message]')?.textContent).toContain('Stopped by you after 1 token');
    expect(q(f, '[data-testid=story-text]')?.textContent).toBe('a');
  });

  it('shows the copy result, with a manual fallback when the clipboard is blocked', async () => {
    const { f } = await start((a) => (a.events = streamOf([' upon'])));
    type(f, 'prompt', 'Once');
    (q(f, '[data-testid=write]') as HTMLButtonElement).click();
    await f.whenStable();
    f.detectChanges();

    const written: string[] = [];
    spyOn(navigator.clipboard, 'writeText').and.callFake(async (t: string) => void written.push(t));
    (q(f, '[data-testid=copy]') as HTMLButtonElement).click();
    await f.whenStable();
    f.detectChanges();
    expect(written).toEqual(['Once upon']);
    expect(q(f, '[data-testid=copy-ok]')).not.toBeNull();

    (navigator.clipboard.writeText as jasmine.Spy).and.rejectWith(new Error('blocked'));
    (q(f, '[data-testid=copy]') as HTMLButtonElement).click();
    await f.whenStable();
    f.detectChanges();
    expect((q(f, '#manual-copy') as HTMLTextAreaElement).value).toBe('Once upon');
  });

  it('maps a server 400 onto the field', async () => {
    const { f, api } = await start();
    const { ApiValidationError } = await import('./api/stories-api.service');
    api.generateError = new ApiValidationError('Invalid', { seed: ['Seed must be a whole number.'] });
    type(f, 'prompt', 'x');
    (q(f, '[data-testid=write]') as HTMLButtonElement).click();
    await f.whenStable();
    f.detectChanges();
    expect(q(f, '[data-testid=error-seed]')?.textContent).toContain('Seed must be a whole number.');
    expect((q(f, '[data-testid=write]') as HTMLButtonElement).disabled).toBeTrue();
  });

  it('resets numbers to the defaults', async () => {
    const { f } = await start();
    type(f, 'seed', '7');
    (q(f, '[data-testid=reset]') as HTMLButtonElement).click();
    f.detectChanges();
    expect((q(f, '#seed') as HTMLInputElement).value).toBe('42');
  });
});
