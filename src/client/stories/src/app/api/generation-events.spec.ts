import { GenerationStreamError, checkedGenerateEvents, parseGenerateEvent } from './generation-events';
import { GenerateEvent } from './models';

async function* from(records: unknown[]): AsyncGenerator<unknown> {
  for (const r of records) yield r;
}

async function run(records: unknown[]): Promise<GenerateEvent[]> {
  const out: GenerateEvent[] = [];
  for await (const e of checkedGenerateEvents(from(records))) out.push(e);
  return out;
}

const started = { type: 'started', totalSteps: 3, contextLength: 128, promptTokens: [{ id: 1, display: 'a' }] };
const step = (n: number) => ({ type: 'step', step: n, tokenId: 5, display: 'a', text: 'a', probability: 0.5, sampledProbability: 0.5, contextStart: 0, candidates: [] });
const completed = (n: number) => ({ type: 'completed', generatedTokens: n, finishReason: 'length', text: 'aa' });

describe('parseGenerateEvent', () => {
  it('accepts each record type', () => {
    expect(parseGenerateEvent(started).type).toBe('started');
    expect(parseGenerateEvent(step(0)).type).toBe('step');
    expect(parseGenerateEvent(completed(0)).type).toBe('completed');
    expect(parseGenerateEvent({ type: 'error', code: 'x', message: 'm' }).type).toBe('error');
  });

  it('rejects an unknown type, a missing type and missing fields', () => {
    expect(() => parseGenerateEvent({ type: 'other' })).toThrowError(GenerationStreamError);
    expect(() => parseGenerateEvent({ step: 0 })).toThrowError(GenerationStreamError);
    expect(() => parseGenerateEvent({ type: 'step', step: 0 })).toThrowError(GenerationStreamError);
    expect(() => parseGenerateEvent({ type: 'completed', generatedTokens: 1, finishReason: 'x', text: '' })).toThrowError(
      GenerationStreamError,
    );
    expect(() => parseGenerateEvent(5)).toThrowError(GenerationStreamError);
  });
});

describe('checkedGenerateEvents', () => {
  it('yields a complete stream and stops at the terminal record', async () => {
    const events = await run([started, step(0), step(1), completed(2), step(2)]);
    expect(events.map((e) => e.type)).toEqual(['started', 'step', 'step', 'completed']);
  });

  it('accepts an error record as the terminal one', async () => {
    const events = await run([started, step(0), { type: 'error', code: 'generation_failed', message: 'no' }]);
    expect(events.at(-1)?.type).toBe('error');
  });

  it('fails when the stream ends without a terminal record, after yielding what arrived', async () => {
    const seen: string[] = [];
    await expectAsync(
      (async () => {
        for await (const e of checkedGenerateEvents(from([started, step(0)]))) seen.push(e.type);
      })(),
    ).toBeRejectedWithError(GenerationStreamError, /closed before/);
    expect(seen).toEqual(['started', 'step']);
  });

  it('fails on a step out of order, a record before start, more steps than announced and a wrong count', async () => {
    await expectAsync(run([started, step(1)])).toBeRejectedWithError(GenerationStreamError);
    await expectAsync(run([step(0)])).toBeRejectedWithError(GenerationStreamError);
    await expectAsync(run([{ ...started, totalSteps: 1 }, step(0), step(1)])).toBeRejectedWithError(GenerationStreamError);
    await expectAsync(run([started, step(0), completed(2)])).toBeRejectedWithError(GenerationStreamError);
    await expectAsync(run([started, started])).toBeRejectedWithError(GenerationStreamError);
  });
});
