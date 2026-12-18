import { GenerateEvent } from './models';

/** A generation stream that broke the protocol: bad record, wrong order, or a connection that ended early. */
export class GenerationStreamError extends Error {}

const isObject = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null;
const isCount = (v: unknown): v is number => typeof v === 'number' && Number.isInteger(v) && v >= 0;

/** Checks the shape of one record. Only the fields the client uses are required. */
export function parseGenerateEvent(raw: unknown): GenerateEvent {
  if (!isObject(raw)) throw new GenerationStreamError('The server sent a record that is not an object.');
  switch (raw['type']) {
    case 'started':
      if (isCount(raw['totalSteps']) && isCount(raw['contextLength']) && Array.isArray(raw['promptTokens'])) {
        return raw as unknown as GenerateEvent;
      }
      throw new GenerationStreamError('The server sent an invalid start record.');
    case 'step':
      if (
        isCount(raw['step']) &&
        isCount(raw['tokenId']) &&
        typeof raw['display'] === 'string' &&
        typeof raw['text'] === 'string' &&
        Array.isArray(raw['candidates'])
      ) {
        return raw as unknown as GenerateEvent;
      }
      throw new GenerationStreamError('The server sent an invalid step record.');
    case 'completed':
      if (
        isCount(raw['generatedTokens']) &&
        (raw['finishReason'] === 'endOfStory' || raw['finishReason'] === 'length') &&
        typeof raw['text'] === 'string'
      ) {
        return raw as unknown as GenerateEvent;
      }
      throw new GenerationStreamError('The server sent an invalid completion record.');
    case 'error':
      if (typeof raw['code'] === 'string' && typeof raw['message'] === 'string') return raw as unknown as GenerateEvent;
      throw new GenerationStreamError('The server sent an invalid error record.');
    case undefined:
      throw new GenerationStreamError('The server sent a record without a type.');
    default:
      throw new GenerationStreamError('The server sent a record of an unknown type.');
  }
}

/**
 * Validates decoded records and yields typed events: started, steps with contiguous indices, then exactly one
 * completed or error record, after which the generator returns. It throws if a record is malformed or out of
 * order, if the completion count disagrees with the steps received, or if the records end before a terminal one.
 * Events yielded before a throw stay valid.
 */
export async function* checkedGenerateEvents(records: AsyncIterable<unknown>): AsyncGenerator<GenerateEvent> {
  let total: number | null = null;
  let received = 0;
  for await (const raw of records) {
    const event = parseGenerateEvent(raw);
    if (event.type === 'started') {
      if (total !== null) throw new GenerationStreamError('The server sent a second start record.');
      total = event.totalSteps;
      yield event;
      continue;
    }
    if (total === null) throw new GenerationStreamError('The server sent a record before the start record.');
    if (event.type === 'step') {
      if (event.step !== received) {
        throw new GenerationStreamError(`Expected step ${received} but the server sent step ${event.step}.`);
      }
      if (received >= total) throw new GenerationStreamError('The server sent more steps than it announced.');
      received++;
      yield event;
      continue;
    }
    if (event.type === 'completed' && event.generatedTokens !== received) {
      throw new GenerationStreamError(
        `The server reported completion after ${event.generatedTokens} tokens, but ${received} arrived.`,
      );
    }
    yield event;
    return;
  }
  throw new GenerationStreamError(`The connection closed before the server finished (${received} tokens arrived).`);
}
