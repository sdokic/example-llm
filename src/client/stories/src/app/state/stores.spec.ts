import { TestBed } from '@angular/core/testing';
import { GenerationStreamError } from '../api/generation-events';
import {
  ApiUnavailableError,
  ApiUnreachableError,
  ApiValidationError,
  StoriesApi,
} from '../api/stories-api.service';
import { MODEL, STATUS_MISSING, StubApi, streamOf } from '../testing/fixtures';
import { ModelStore } from './model.store';
import { WriteStore } from './write.store';

function setup(): { api: StubApi; models: ModelStore; write: WriteStore } {
  const api = new StubApi();
  TestBed.configureTestingModule({ providers: [{ provide: StoriesApi, useValue: api }] });
  return { api, models: TestBed.inject(ModelStore), write: TestBed.inject(WriteStore) };
}

async function ready(prompt = 'Once'): Promise<ReturnType<typeof setup>> {
  const s = setup();
  await s.models.load();
  s.write.ensureDefaults();
  s.write.setField('prompt', prompt);
  return s;
}

describe('ModelStore', () => {
  it('is ready with limits and a one-line summary', async () => {
    const { models } = setup();
    expect(models.availability()).toBe('loading');
    await models.load();
    expect(models.availability()).toBe('ready');
    expect(models.limits()?.maxTokens.max).toBe(512);
    expect(models.summary()).toBe('4 blocks, d_model 128, 1,331,968 parameters, 4,096-token vocabulary');
  });

  it('is unreachable when the API does not answer, and Retry recovers', async () => {
    const { api, models } = setup();
    api.statusResult = new ApiUnreachableError('down');
    await models.load();
    expect(models.availability()).toBe('unreachable');
    expect(models.limits()).toBeNull();

    api.statusResult = { available: true, problems: [], howToFix: [] };
    await models.load();
    expect(models.availability()).toBe('ready');
  });

  it('keeps the problems and the commands when no model is available', async () => {
    const { api, models } = setup();
    api.statusResult = STATUS_MISSING;
    await models.load();
    expect(models.availability()).toBe('unavailable');
    expect(models.problems()[0].code).toBe('weights-missing');
    expect(models.howToFix().length).toBe(1);
    expect(models.ready()).toBeFalse();
  });

  it('treats a 503 on the model route as unavailable', async () => {
    const { api, models } = setup();
    api.modelResult = new ApiUnavailableError('No model.', 'weights-missing');
    await models.load();
    expect(models.availability()).toBe('unavailable');
    expect(models.errorMessage()).toBe('No model.');
  });
});

describe('WriteStore form', () => {
  it('fills the defaults once and keeps later edits', async () => {
    const { write } = await ready();
    expect(write.fields().maxTokens).toBe('200');
    write.setField('maxTokens', '50');
    write.ensureDefaults();
    expect(write.fields().maxTokens).toBe('50');
  });

  it('cannot write while a field is invalid or the API is unavailable', async () => {
    const { write, api, models } = await ready();
    expect(write.canWrite()).toBeTrue();
    write.setField('temperature', '0');
    expect(write.errors().temperature).toBeDefined();
    expect(write.canWrite()).toBeFalse();
    await write.write();
    expect(api.requests.length).toBe(0);

    api.statusResult = STATUS_MISSING;
    await models.load();
    expect(write.canWrite()).toBeFalse();
  });

  it('resets numbers to the defaults and keeps the prompt', async () => {
    const { write } = await ready('Keep me');
    write.setField('seed', '7');
    write.resetToDefaults();
    expect(write.fields().seed).toBe('42');
    expect(write.fields().prompt).toBe('Keep me');
  });

  it('maps a 400 back to its field and clears it when the field is edited', async () => {
    const { write, api } = await ready();
    api.generateError = new ApiValidationError('Invalid', { topK: ['Top-k is too big.'] });
    await write.write();
    expect(write.state()).toBe('idle');
    expect(write.errors().topK).toBe('Top-k is too big.');
    expect(write.canWrite()).toBeFalse();
    write.setField('topK', '10');
    expect(write.errors().topK).toBeUndefined();
    expect(write.canWrite()).toBeTrue();
  });
});

describe('WriteStore run', () => {
  it('goes through connecting and writing to completed, with text from every step', async () => {
    const { write, api } = await ready('Once upon');
    api.events = streamOf([' a', ' time'], 'endOfStory');
    const states: string[] = [];
    const done = write.write();
    states.push(write.state());
    await done;
    expect(states).toEqual(['connecting']);
    expect(write.state()).toBe('completed');
    expect(write.runPrompt()).toBe('Once upon');
    expect(write.generated()).toBe(' a time');
    expect(write.tokens()).toBe(2);
    expect(write.finishReason()).toBe('endOfStory');
    expect(write.announcement()).toContain('the model ended the story');
    expect(write.busy()).toBeFalse();
  });

  it('reports the token limit as its own finish reason', async () => {
    const { write, api } = await ready();
    api.events = streamOf(['x'], 'length');
    await write.write();
    expect(write.finishReason()).toBe('length');
    expect(write.announcement()).toContain('token limit');
  });

  it('sends the form values, with 20 candidates', async () => {
    const { write, api } = await ready('Hi');
    write.setField('topK', '0');
    await write.write();
    expect(api.requests[0]).toEqual({ prompt: 'Hi', temperature: 0.8, topK: 0, seed: 42, maxTokens: 200, candidates: 20 });
  });

  it('stops on request and keeps the text received', async () => {
    const { write, api } = await ready();
    let release!: () => void;
    api.holdAfterFirstStep = new Promise<void>((r) => (release = r));
    api.events = streamOf(['a', 'b', 'c']);
    const done = write.write();
    await Promise.resolve();
    await new Promise((r) => setTimeout(r));
    expect(write.generated()).toBe('a');
    expect(write.state()).toBe('writing');
    write.stop();
    release();
    await done;
    expect(write.state()).toBe('stopped');
    expect(write.generated()).toBe('a');
    expect(write.announcement()).toContain('Stopped after 1 token');
  });

  it('fails when the records end without a terminal one, and keeps the text', async () => {
    const { write, api } = await ready();
    api.events = streamOf(['a', 'b']).slice(0, 3);
    await write.write();
    expect(write.state()).toBe('failed');
    expect(write.errorMessage()).toContain('closed');
    expect(write.generated()).toBe('ab');
  });

  it('fails with the server message on an error record', async () => {
    const { write, api } = await ready();
    api.events = [
      { type: 'started', totalSteps: 5, contextLength: 128, promptTokens: [] },
      { type: 'error', code: 'generation_failed', message: 'Generation failed. Try again.' },
    ];
    await write.write();
    expect(write.state()).toBe('failed');
    expect(write.errorMessage()).toBe('Generation failed. Try again.');
  });

  it('fails on a network error, a busy server and a protocol error', async () => {
    const { write, api } = await ready();
    api.generateError = new ApiUnreachableError('The stories API did not answer.');
    await write.write();
    expect(write.errorMessage()).toBe('The stories API did not answer.');

    api.generateError = new ApiUnavailableError('x', 'busy');
    await write.write();
    expect(write.errorMessage()).toContain('busy');

    api.generateError = new GenerationStreamError('bad record');
    await write.write();
    expect(write.state()).toBe('failed');
    expect(write.errorMessage()).toBe('bad record');
  });

  it('starts every run from a clean story', async () => {
    const { write, api } = await ready();
    api.events = streamOf(['first']);
    await write.write();
    api.events = streamOf(['second']);
    await write.write();
    expect(write.generated()).toBe('second');
    expect(write.tokens()).toBe(1);
  });

  it('gives the same text for the same settings, exactly as the stream carried it', async () => {
    const { write, api } = await ready();
    api.events = streamOf(['Once', ' upon', '\n', ' a', ' time', ' é']);
    await write.write();
    const first = write.generated();
    await write.write();
    expect(write.generated()).toBe(first);
    expect(first).toBe('Once upon\n a time é');
  });

  it('shows text of a split character only when the server sends it', async () => {
    const { write, api } = await ready();
    // The server sends "" for the first byte of a character and the whole character with the next token.
    api.events = streamOf(['Hi ', '', '😀']);
    await write.write();
    expect(write.generated()).toBe('Hi 😀');
  });

  it('takes the final text from the completed record, which includes leftover characters', async () => {
    const { write, api } = await ready();
    const events = streamOf(['a']);
    (events[2] as { text: string }).text = 'a�';
    api.events = events;
    await write.write();
    expect(write.generated()).toBe('a�');
  });
});

describe('WriteStore use as prompt', () => {
  it('moves prompt and story into the prompt box', async () => {
    const { write, api } = await ready('Once');
    api.events = streamOf([' upon']);
    await write.write();
    write.useResultAsPrompt();
    expect(write.fields().prompt).toBe('Once upon');
    expect(write.promptPreview()).toBeNull();
  });

  it('asks first when the result is longer than the prompt limit, then keeps the last part', async () => {
    const { write, api } = await ready('Start ');
    api.events = streamOf(['y'.repeat(MODEL.capabilities.generation.maxPromptChars)]);
    await write.write();
    write.useResultAsPrompt();
    const preview = write.promptPreview();
    expect(preview?.full).toBe(2006);
    expect(preview?.kept.length).toBe(2000);
    expect(write.fields().prompt).toBe('Start ');
    write.confirmPreview();
    expect(write.fields().prompt.length).toBe(2000);
    expect(write.promptPreview()).toBeNull();
  });
});
