import { GenerationStreamError, checkedGenerateEvents, parseGenerateEvent } from './generation-events';
import { GenerateEvent } from './models';

const started = (total = 2) => ({ type: 'started', streamVersion: 2, totalSteps: total, contextLength: 16 });
const step = (n: number) => ({ type: 'step', step: n, token: 1, text: 'a', probabilities: [0.5], contextStart: 0 });
const completed = (n = 2) => ({ type: 'completed', generatedSteps: n, finishReason: 'steps' });

async function* of(...records: unknown[]): AsyncGenerator<unknown> {
  for (const r of records) yield r;
}

async function drain(records: AsyncIterable<unknown>, expected?: number): Promise<{ events: GenerateEvent[]; error: unknown }> {
  const events: GenerateEvent[] = [];
  let error: unknown = null;
  try {
    for await (const e of checkedGenerateEvents(records, expected)) events.push(e);
  } catch (e) {
    error = e;
  }
  return { events, error };
}

describe('checkedGenerateEvents', () => {
  it('accepts started, contiguous steps and one completion, then stops reading', async () => {
    let afterTerminalRead = false;
    async function* records() {
      yield started();
      yield step(0);
      yield step(1);
      yield completed();
      afterTerminalRead = true;
      yield step(2);
    }
    const { events, error } = await drain(records(), 2);
    expect(error).toBeNull();
    expect(events.map((e) => e.type)).toEqual(['started', 'step', 'step', 'completed']);
    expect(afterTerminalRead).toBeFalse();
  });

  it('ends with an error event as a terminal event', async () => {
    const { events, error } = await drain(of(started(), step(0), { type: 'error', code: 'generation_failed', message: 'x' }));
    expect(error).toBeNull();
    expect(events[events.length - 1].type).toBe('error');
  });

  it('treats the expected number of steps without a completion as an interruption', async () => {
    const { events, error } = await drain(of(started(), step(0), step(1)));
    expect(events.length).toBe(3);
    expect(error).toBeInstanceOf(GenerationStreamError);
  });

  it('fails on an empty stream', async () => {
    expect((await drain(of())).error).toBeInstanceOf(GenerationStreamError);
  });

  it('rejects a missing, duplicate or wrong start', async () => {
    expect((await drain(of(step(0)))).error).toBeInstanceOf(GenerationStreamError);
    expect((await drain(of(started(), started()))).error).toBeInstanceOf(GenerationStreamError);
    expect((await drain(of(started(3)), 2)).error).toBeInstanceOf(GenerationStreamError);
  });

  it('rejects out-of-order, repeated and surplus steps', async () => {
    expect((await drain(of(started(), step(1)))).error).toBeInstanceOf(GenerationStreamError);
    expect((await drain(of(started(), step(0), step(0)))).error).toBeInstanceOf(GenerationStreamError);
    expect((await drain(of(started(1), step(0), step(1)))).error).toBeInstanceOf(GenerationStreamError);
  });

  it('rejects a completion whose counts disagree with the steps received', async () => {
    const early = await drain(of(started(), step(0), completed(1)));
    expect(early.error).toBeInstanceOf(GenerationStreamError);
    expect(early.events.map((e) => e.type)).toEqual(['started', 'step']);
    expect((await drain(of(started(), step(0), step(1), completed(5)))).error).toBeInstanceOf(GenerationStreamError);
  });

  it('explains a legacy step-only record', async () => {
    const { error } = await drain(of({ step: 0, token: 1, text: 'a', probabilities: [], contextStart: 0 }));
    expect((error as Error).message).toContain('step-only');
  });
});

describe('parseGenerateEvent', () => {
  it('rejects malformed shapes', () => {
    const bad: unknown[] = [
      null,
      7,
      { type: 'nope' },
      { type: 'started', streamVersion: 1, totalSteps: 2, contextLength: 16 },
      { type: 'step', step: 0, token: 1, text: 5, probabilities: [], contextStart: 0 },
      { type: 'step', step: -1, token: 1, text: 'a', probabilities: [], contextStart: 0 },
      { type: 'completed', generatedSteps: 2, finishReason: 'other' },
      { type: 'error', code: 1, message: 'x' },
    ];
    for (const b of bad) expect(() => parseGenerateEvent(b)).toThrowError(GenerationStreamError);
  });
});
