import { ComponentFixture, TestBed } from '@angular/core/testing';
import { Router, provideRouter } from '@angular/router';
import { StoriesApi } from '../api/stories-api.service';
import { App } from '../app';
import { routes } from '../app.routes';
import { StubApi, token, tokenizeResponse } from '../testing/fixtures';
import { TOKENIZE_DEBOUNCE_MS } from './tokens.store';
import { hex, isPartial, visibleSpaces } from './token-format';

const el = (f: ComponentFixture<unknown>) => f.nativeElement as HTMLElement;
const q = (f: ComponentFixture<unknown>, sel: string) => el(f).querySelector(sel) as HTMLElement | null;
const qa = (f: ComponentFixture<unknown>, sel: string) => Array.from(el(f).querySelectorAll(sel)) as HTMLElement[];
const text = (f: ComponentFixture<unknown>, sel: string) => q(f, sel)?.textContent?.replace(/\s+/g, ' ').trim();

async function settle(f: ComponentFixture<unknown>, wait = TOKENIZE_DEBOUNCE_MS + 60): Promise<void> {
  await new Promise((r) => setTimeout(r, wait));
  await f.whenStable();
  f.detectChanges();
}

async function start(configure?: (api: StubApi) => void): Promise<{ f: ComponentFixture<App>; api: StubApi }> {
  const api = new StubApi();
  configure?.(api);
  TestBed.configureTestingModule({ providers: [{ provide: StoriesApi, useValue: api }, provideRouter(routes)] });
  const f = TestBed.createComponent(App);
  await TestBed.inject(Router).navigateByUrl('/tokens');
  f.detectChanges();
  await f.whenStable();
  f.detectChanges();
  await settle(f);
  return { f, api };
}

function type(f: ComponentFixture<unknown>, id: string, value: string): void {
  const input = q(f, '#' + id) as HTMLInputElement;
  input.value = value;
  input.dispatchEvent(new Event('input'));
  f.detectChanges();
}

describe('token formatting', () => {
  it('shows spaces as dots, bytes as hex and detects half characters', () => {
    expect(visibleSpaces(' upon a')).toBe('·upon·a');
    expect(hex([0xe2, 0x0a, 0x41])).toBe('E2 0A 41');
    expect(isPartial([0xe2])).toBeTrue();
    expect(isPartial([0xc3, 0xa9])).toBeFalse();
    expect(isPartial([65, 66])).toBeFalse();
  });
});

describe('Tokens screen', () => {
  it('starts with the example sentence and renders one chip per server token with its id', async () => {
    const { f, api } = await start();
    expect((q(f, '#token-text') as HTMLTextAreaElement).value).toBe('Once upon a time, a little dog named Max.');
    expect(api.tokenizeCalls).toEqual(['Once upon a time, a little dog named Max.']);
    const chips = qa(f, '.chip');
    expect(chips.length).toBe(9);
    expect(chips[1].getAttribute('aria-label')).toBe("token 2, text ' upon', id 301");
    expect(chips[1].textContent).toContain('·upon');
    expect(chips[1].textContent).toContain('301');
  });

  it('shows the counts and the round trip', async () => {
    const { f } = await start();
    const summary = text(f, '[data-testid=token-summary]')!;
    expect(summary).toContain('9 tokens from 41 characters');
    expect(summary).toContain('4.56 characters per token');
    expect(q(f, '[data-testid=round-trip-ok]')).not.toBeNull();
    expect(q(f, '[data-testid=round-trip-bad]')).toBeNull();
  });

  it('shows an error when the decoded text differs from the input', async () => {
    const { f } = await start((a) => (a.tokenizeFn = (t) => Promise.resolve(tokenizeResponse(t, t + '?'))));
    expect(q(f, '[data-testid=round-trip-bad]')).not.toBeNull();
  });

  it('groups tokens of one piece and says what the dots and underlines mean', async () => {
    const { f } = await start(
      (a) =>
        (a.tokenizeFn = (t) =>
          Promise.resolve({
            ...tokenizeResponse(t),
            tokens: [token(300, 'Zor', 0), token(301, 'bo', 0), token(302, ' ran', 1)],
          })),
    );
    const groups = qa(f, '.piece');
    expect(groups.map((g) => g.querySelectorAll('.chip').length)).toEqual([2, 1]);
    expect(text(f, '[data-testid=chips]')).toContain('Zor');
    expect(el(f).textContent).toContain('A dot is a space');
  });

  it('marks partial bytes and the end token with words, not only color', async () => {
    const { f } = await start(
      (a) =>
        (a.tokenizeFn = (t) =>
          Promise.resolve({
            ...tokenizeResponse(t),
            tokens: [token(226, '\\xE2', 0, { bytes: [0xe2], kind: 'byte' }), token(256, '<|endoftext|>', 1)],
          })),
    );
    const chips = qa(f, '.chip');
    expect(chips[0].textContent).toContain('partial');
    expect(chips[1].textContent).toContain('END');
    expect(chips[1].getAttribute('aria-label')).toContain('end-of-story token');
  });

  it('shows an empty state for empty text and sends nothing', async () => {
    const { f, api } = await start();
    const calls = api.tokenizeCalls.length;
    type(f, 'token-text', '');
    await settle(f);
    expect(q(f, '[data-testid=tokens-empty]')).not.toBeNull();
    expect(qa(f, '.chip').length).toBe(0);
    expect(api.tokenizeCalls.length).toBe(calls);
  });

  it('turns the counter into an error for a too-long text and sends nothing', async () => {
    const { f, api } = await start();
    const calls = api.tokenizeCalls.length;
    type(f, 'token-text', 'a'.repeat(2001));
    await settle(f);
    expect(text(f, '[data-testid=token-count]')).toContain('2,001 / 2,000');
    expect(text(f, '[data-testid=token-count]')).toContain('too long');
    expect(q(f, '#token-text')?.getAttribute('aria-invalid')).toBe('true');
    expect(api.tokenizeCalls.length).toBe(calls);
  });

  it('fills the box from the four examples', async () => {
    const { f } = await start();
    const buttons = qa(f, '[aria-label="Example texts"] button');
    expect(buttons.length).toBe(4);
    buttons[3].click();
    f.detectChanges();
    expect((q(f, '#token-text') as HTMLTextAreaElement).value).toBe('The end.<|endoftext|>');
  });

  it('disables the box when the API is unavailable', async () => {
    const { f } = await start((a) => (a.statusResult = { available: false, problems: [], howToFix: [] }));
    expect((q(f, '#token-text') as HTMLTextAreaElement).disabled).toBeTrue();
  });
});

describe('Token detail', () => {
  it('is empty until a token is selected', async () => {
    const { f } = await start();
    expect(q(f, '[data-testid=detail-empty]')).not.toBeNull();
  });

  it('shows id, text, hex bytes, length, kind and the two parts of a learned token, which can be selected in turn', async () => {
    const { f } = await start();
    qa(f, '.chip')[1].click(); // id 301
    f.detectChanges();
    await settle(f, 50);
    expect(text(f, '[data-testid=detail-id]')).toBe('301');
    expect(text(f, '[data-testid=detail-text]')).toBe('·upon');
    expect(text(f, '[data-testid=detail-hex]')).toBe('20 75 70 6F 6E');
    expect(text(f, '[data-testid=detail-length]')).toBe('5 bytes');
    expect(text(f, '[data-testid=detail-kind]')).toBe('Learned merge');
    const parts = qa(f, '[data-testid=detail-parts] button');
    expect(parts.map((p) => p.textContent?.replace(/\s+/g, ' ').trim())).toEqual(['t299id 299', 't300id 300']);
    expect(qa(f, '.chip')[1].getAttribute('aria-pressed')).toBe('true');

    parts[0].click();
    f.detectChanges();
    await settle(f, 50);
    expect(text(f, '[data-testid=detail-id]')).toBe('299');
  });

  it('explains a token that is half of a character', async () => {
    const { f } = await start(
      (a) =>
        (a.tokenizeFn = (t) =>
          Promise.resolve({ ...tokenizeResponse(t), tokens: [token(226, '\\xE2', 0, { bytes: [0xe2], kind: 'byte' })] })),
    );
    qa(f, '.chip')[0].click();
    f.detectChanges();
    expect(text(f, '[data-testid=detail-partial]')).toContain('part of a longer character');
    expect(text(f, '[data-testid=detail-hex]')).toBe('E2');
    expect(text(f, '[data-testid=detail-kind]')).toBe('Base byte');
  });

  it('explains the end-of-story token', async () => {
    const { f } = await start(
      (a) => (a.tokenizeFn = (t) => Promise.resolve({ ...tokenizeResponse(t), tokens: [token(256, '<|endoftext|>', 0)] })),
    );
    qa(f, '.chip')[0].click();
    f.detectChanges();
    expect(text(f, '[data-testid=detail-end]')).toContain('end-of-story token');
    expect(text(f, '[data-testid=detail-kind]')).toBe('End-of-story token');
  });

  it('keeps the selection while the token is still there after an edit and clears it otherwise', async () => {
    const { f } = await start();
    qa(f, '.chip')[0].click(); // id 300 "Once"
    f.detectChanges();
    type(f, 'token-text', 'Once upon');
    await settle(f);
    expect(text(f, '[data-testid=detail-id]')).toBe('300');
    type(f, 'token-text', '');
    await settle(f);
    expect(q(f, '[data-testid=detail-empty]')).not.toBeNull();
  });
});

describe('Vocabulary browser', () => {
  async function openVocabulary(): Promise<{ f: ComponentFixture<App>; api: StubApi }> {
    const s = await start();
    qa(s.f, '.nav-pills button')[1].click();
    s.f.detectChanges();
    await settle(s.f, 50);
    return s;
  }

  it('shows a captioned table of 50 rows with id, text, bytes and merge parts', async () => {
    const { f } = await openVocabulary();
    expect(qa(f, 'tbody tr').length).toBe(50);
    expect(qa(f, 'thead th').map((h) => h.textContent?.trim())).toEqual(['Id', 'Text', 'Bytes', 'Made from', 'Action']);
    expect(el(f).querySelector('caption')?.textContent).toContain('page 1 of 82');
    expect(text(f, '[data-testid=vocab-count]')).toContain('4,096 tokens');
    expect(text(f, '[data-testid=vocab-page]')).toBe('Page 1 of 82');
  });

  it('pages forward and back with the buttons', async () => {
    const { f } = await openVocabulary();
    const [previous, next] = qa(f, 'nav[aria-label="Vocabulary pages"] button');
    expect(previous.hasAttribute('disabled')).toBeTrue();
    next.click();
    await settle(f, 50);
    expect(text(f, 'tbody tr:first-child td:first-child')).toBe('50');
    expect(text(f, '[data-testid=vocab-page]')).toBe('Page 2 of 82');
  });

  it('searches by text and shows the match count', async () => {
    const { f, api } = await openVocabulary();
    type(f, 'vocab-search', 't40');
    await settle(f);
    expect(api.vocabularyCalls.at(-1)?.query).toBe('t40');
    expect(text(f, '[data-testid=vocab-count]')).toContain('matches for "t40"');
    expect(qa(f, 'tbody tr').every((r) => r.textContent?.includes('t40'))).toBeTrue();
  });

  it('goes to an id, refuses a bad one, and selecting a row opens the detail panel', async () => {
    const { f } = await openVocabulary();
    type(f, 'vocab-goto', '5000');
    (q(f, '#vocab-goto')!.closest('form') as HTMLFormElement).dispatchEvent(new Event('submit'));
    f.detectChanges();
    expect(text(f, '[data-testid=goto-error]')).toContain('0 to 4,095');

    type(f, 'vocab-goto', '777');
    (q(f, '#vocab-goto')!.closest('form') as HTMLFormElement).dispatchEvent(new Event('submit'));
    await settle(f, 50);
    expect(text(f, '[data-testid=vocab-page]')).toBe('Page 16 of 82');
    (qa(f, 'button[aria-label="Select token 777"]')[0]).click();
    await settle(f, 50);
    expect(text(f, '[data-testid=detail-id]')).toBe('777');
    expect(text(f, '[data-testid=detail-kind]')).toBe('Learned merge');
  });
});
