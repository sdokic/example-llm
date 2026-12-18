import {
  AttentionResponse,
  CopyCheckResponse,
  DecodeResponse,
  TrainingRow,
  TrainingRunResponse,
  GenerateEvent,
  GenerateRequest,
  NextRequest,
  NextResponse,
  StoriesModel,
  StoriesStatus,
  TokenInfo,
  TokenizeResponse,
  VocabularyItem,
  VocabularyQuery,
  VocabularyResponse,
} from '../api/models';
import { StoriesApi } from '../api/stories-api.service';

export const MODEL: StoriesModel = {
  config: { blocks: 4, dModel: 128, heads: 8, headSize: 16, feedForward: 512, context: 128, vocab: 4096 },
  parameters: { total: 1331968, tensors: [] },
  tokenizer: { vocabSize: 4096, endId: 0, identity: 'abc' },
  capabilities: {
    generation: {
      temperature: { min: 0, max: 2, integer: false, minExclusive: true, default: 0.8 },
      topK: { min: 0, max: 4096, integer: true, minExclusive: false, default: 40 },
      maxTokens: { min: 1, max: 512, integer: true, minExclusive: false, default: 200 },
      seed: { min: 0, max: 9007199254740991, integer: true, minExclusive: false, default: 42 },
      candidates: { min: 0, max: 20, integer: true, minExclusive: false, default: 5 },
      maxPromptChars: 2000,
    },
    tokenize: { maxTextChars: 2000 },
    vocabulary: { pageSize: { min: 1, max: 200, integer: true, minExclusive: false, default: 50 }, maxQueryChars: 100 },
    copyCheck: { maxTextChars: 4000, windowChars: { min: 10, max: 200, integer: true, minExclusive: false, default: 40 } },
    next: {
      candidates: { min: 1, max: 30, integer: true, minExclusive: false, default: 10 },
      temperature: { min: 0, max: 2, integer: false, minExclusive: true, default: 0.8 },
      topK: { min: 0, max: 4096, integer: true, minExclusive: false, default: 40 },
      seed: { min: 0, max: 9007199254740991, integer: true, minExclusive: false, default: 42 },
      maxTextChars: 2000,
    },
  },
  notices: ['It only continues stories. It is not a chatbot.', 'It is small and drifts off topic.', 'License cdla-sharing-1.0.'],
};

export const STATUS_OK: StoriesStatus = { available: true, problems: [], howToFix: [] };

export const STATUS_MISSING: StoriesStatus = {
  available: false,
  problems: [{ code: 'weights-missing', message: 'The weights file is missing.' }],
  howToFix: ['dotnet run -c Release --project src/llm/stories/Llm.Stories.Trainer -- train'],
};

/** A well-formed stream: started, one step per piece, completed. */
export function streamOf(pieces: string[], reason: 'endOfStory' | 'length' = 'length', total = 200): GenerateEvent[] {
  return [
    { type: 'started', totalSteps: total, contextLength: 128, promptTokens: [{ id: 500, display: 'Once' }] },
    ...pieces.map((text, step) => ({
      type: 'step' as const,
      step,
      tokenId: step + 1,
      display: text,
      text,
      probability: 0.5,
      sampledProbability: 0.6,
      contextStart: 0,
      // The chosen token is the most likely one, then two others; the last is outside top-k.
      candidates: [
        { tokenId: step + 1, display: text, probability: 0.5, keptByTopK: true },
        { tokenId: 900, display: ' x', probability: 0.3, keptByTopK: true },
        { tokenId: 901, display: ' y', probability: 0.1, keptByTopK: false },
      ],
    })),
    { type: 'completed', generatedTokens: pieces.length, finishReason: reason, text: pieces.join('') },
  ];
}

/** A stand-in for StoriesApi. `generate` replays `events`, or whatever `onGenerate` returns. */
export class StubApi implements Pick<StoriesApi, 'status' | 'model' | 'generate' | 'tokenize' | 'vocabulary' | 'next' | 'decode' | 'trainingRun' | 'copyCheck' | 'attention'> {
  statusResult: StoriesStatus | Error = STATUS_OK;
  modelResult: StoriesModel | Error = MODEL;
  events: GenerateEvent[] = streamOf(['Once', ' upon']);
  generateError: Error | null = null;
  requests: GenerateRequest[] = [];
  /** When set, the generator waits for this promise after the first step (to test Stop). */
  holdAfterFirstStep: Promise<void> | null = null;

  tokenizeCalls: string[] = [];
  vocabularyCalls: VocabularyQuery[] = [];
  /** Replace to control answers (for example to resolve two requests out of order). */
  tokenizeFn: (text: string, signal: AbortSignal) => Promise<TokenizeResponse> = (text) =>
    Promise.resolve(tokenizeResponse(text));
  vocabularyFn: (q: VocabularyQuery, signal: AbortSignal) => Promise<VocabularyResponse> = (q) =>
    Promise.resolve(vocabularyPage(q));

  attentionCalls: { text: string; block: number }[] = [];
  attentionFn: (text: string, block: number, signal: AbortSignal) => Promise<AttentionResponse> = (text, block) =>
    Promise.resolve(attentionResponse(text, block));

  attention(text: string, block: number, signal: AbortSignal): Promise<AttentionResponse> {
    this.attentionCalls.push({ text, block });
    return this.attentionFn(text, block, signal);
  }

  trainingRunResult: TrainingRunResponse = trainingRunResponse();
  trainingRunFn: (signal: AbortSignal) => Promise<TrainingRunResponse> = () => Promise.resolve(this.trainingRunResult);
  copyCheckCalls: { text: string; windowChars: number | null }[] = [];
  copyCheckFn: (text: string, windowChars: number | null, signal: AbortSignal) => Promise<CopyCheckResponse> = (text) =>
    Promise.resolve({ textLength: text.length, windowChars: 40, windows: 10, matchingWindows: 0, longestPassage: 0, longestPassageText: '', copiedRanges: [] });

  trainingRun(signal: AbortSignal): Promise<TrainingRunResponse> {
    return this.trainingRunFn(signal);
  }

  copyCheck(text: string, windowChars: number | null, signal: AbortSignal): Promise<CopyCheckResponse> {
    this.copyCheckCalls.push({ text, windowChars });
    return this.copyCheckFn(text, windowChars, signal);
  }

  nextCalls: NextRequest[] = [];
  decodeCalls: number[][] = [];
  nextFn: (request: NextRequest, signal: AbortSignal) => Promise<NextResponse> = (r) => Promise.resolve(nextResponse(r));
  decodeFn: (ids: number[], signal: AbortSignal) => Promise<DecodeResponse> = (ids) =>
    Promise.resolve({ text: ids.map((id) => `t${id}`).join(' '), pendingBytes: 0 });

  next(request: NextRequest, signal: AbortSignal): Promise<NextResponse> {
    this.nextCalls.push(request);
    return this.nextFn(request, signal);
  }

  decode(ids: number[], signal: AbortSignal): Promise<DecodeResponse> {
    this.decodeCalls.push(ids);
    return this.decodeFn(ids, signal);
  }

  tokenize(text: string, signal: AbortSignal): Promise<TokenizeResponse> {
    this.tokenizeCalls.push(text);
    return this.tokenizeFn(text, signal);
  }

  vocabulary(q: VocabularyQuery, signal: AbortSignal): Promise<VocabularyResponse> {
    this.vocabularyCalls.push(q);
    return this.vocabularyFn(q, signal);
  }

  status(): Promise<StoriesStatus> {
    return this.statusResult instanceof Error ? Promise.reject(this.statusResult) : Promise.resolve(this.statusResult);
  }

  model(): Promise<StoriesModel> {
    return this.modelResult instanceof Error ? Promise.reject(this.modelResult) : Promise.resolve(this.modelResult);
  }

  async *generate(request: GenerateRequest, signal: AbortSignal): AsyncGenerator<GenerateEvent> {
    this.requests.push(request);
    if (this.generateError) throw this.generateError;
    let n = 0;
    for (const e of this.events) {
      if (signal.aborted) throw new DOMException('aborted', 'AbortError');
      yield e;
      if (e.type === 'step' && n++ === 0 && this.holdAfterFirstStep) {
        await this.holdAfterFirstStep;
        if (signal.aborted) throw new DOMException('aborted', 'AbortError');
      }
    }
  }
}

// ---- tokens ----

export function token(id: number, display: string, pieceIndex = 0, extra: Partial<TokenInfo> = {}): TokenInfo {
  const bytes = extra.bytes ?? [...display].map((c) => c.charCodeAt(0));
  const kind = id === 256 ? 'end' : id < 256 ? 'byte' : 'merge';
  return { id, display, byteLength: bytes.length, isEnd: id === 256, pieceIndex, bytes, kind, ...extra };
}

/** A fake tokenization: one token per word, a space belongs to the next word (like the real splitter). */
export function tokenizeResponse(text: string, decoded = text): TokenizeResponse {
  const words = text.match(/ ?[^ ]+/g) ?? [];
  const tokens = words.map((w, i) => token(300 + i, w, i));
  return {
    tokens,
    characters: text.length,
    tokenCount: tokens.length,
    charactersPerToken: tokens.length === 0 ? 0 : text.length / tokens.length,
    decoded,
  };
}

/** A fake vocabulary of 4096 tokens: ids 0 to 255 bytes, 256 end, the rest merges of the two previous ids. */
export function vocabularyItem(id: number): VocabularyItem {
  if (id === 256) return { ...token(256, '<|endoftext|>'), left: null, right: null };
  if (id < 256) return { ...token(id, String.fromCharCode(id)), left: null, right: null };
  return { ...token(id, `t${id}`), left: id - 2, right: id - 1 };
}

export function vocabularyPage(q: VocabularyQuery, size = 4096): VocabularyResponse {
  const ids = Array.from({ length: size }, (_, i) => i).filter(
    (id) => q.query === '' || String(id) === q.query || vocabularyItem(id).display.includes(q.query),
  );
  return { total: ids.length, offset: q.offset, limit: q.limit, items: ids.slice(q.offset, q.offset + q.limit).map(vocabularyItem) };
}

// ---- next token ----

const NEXT_CANDIDATES = [
  { tokenId: 700, display: ' girl', probability: 0.3, keptByTopK: true, sampledProbability: 0.5, bytes: [32, 103] },
  { tokenId: 701, display: ' boy', probability: 0.2, keptByTopK: true, sampledProbability: 0.3, bytes: [32, 98] },
  { tokenId: 702, display: ' dog', probability: 0.1, keptByTopK: true, sampledProbability: 0.2, bytes: [32, 100] },
  { tokenId: 703, display: ' cat', probability: 0.05, keptByTopK: false, sampledProbability: 0, bytes: [32, 99] },
  { tokenId: 195, display: '\\xC3', probability: 0.01, keptByTopK: false, sampledProbability: 0, bytes: [195] },
];

/** A fake next-token answer. A pick adds " p<id>" to the text; a draw picks id 702 (" dog"). */
export function nextResponse(r: NextRequest): NextResponse {
  const candidates = NEXT_CANDIDATES.slice(0, r.candidates);
  const picked = r.draw ? [...r.pickedTokenIds, 702] : r.pickedTokenIds;
  const listed = candidates.reduce((sum, c) => sum + c.probability, 0);
  return {
    promptTokens: 5 + r.pickedTokenIds.length,
    contextStart: 0,
    candidates,
    otherProbability: 1 - listed,
    entropyBits: 3.5,
    keptCount: r.topK === 0 ? 4096 : r.topK,
    textSoFar: r.text + picked.map((id) => ` p${id}`).join(''),
    pendingBytes: 0,
    drawn: r.draw ? { tokenId: 702, display: ' dog', probability: 0.1, sampledProbability: 0.2, bytes: [32, 100] } : null,
  };
}

// ---- training run ----

/** Rows every 50 steps up to 400: the loss falls, the validation loss is measured every 250 steps, the rate warms up to 0.002. */
export function trainingRows(): TrainingRow[] {
  const rows: TrainingRow[] = [];
  for (let i = 1; i <= 8; i++) {
    const step = i * 50;
    rows.push({
      step,
      learningRate: Math.min(0.002, step * 0.00000667),
      trainLoss: 8 - i * 0.6,
      gradNorm: 1.2 - i * 0.05,
      tokensPerSecond: 6000 + i,
      elapsedSeconds: i * 15,
      validationLoss: step % 250 === 0 ? 8.1 - i * 0.55 : null,
    });
  }
  return rows;
}

export function trainingRunResponse(overrides: Partial<NonNullable<TrainingRunResponse['run']>> = {}): TrainingRunResponse {
  return {
    available: true,
    reasonCode: null,
    reason: null,
    howToFix: [],
    run: {
      config: MODEL.config,
      options: {
        seed: 42, steps: 6000, batch: 16, learningRate: 0.002, warmupSteps: 300, minLearningRateFraction: 0.1,
        beta1: 0.9, beta2: 0.999, epsilon: 1e-8, clipNorm: 1, evalEvery: 250, evalWindows: 64,
      },
      step: 6000,
      tokensPerStep: 2048,
      tokensSeen: 12288000,
      initialValidationLoss: 8.32,
      finalValidationLoss: 2.5208,
      lastTrainLoss: 2.33,
      uniformLoss: 8.3178,
      initialPerplexity: 4100,
      finalPerplexity: 12.43,
      uniformPerplexity: 4096,
      elapsedSeconds: 2180.3,
      tokenizerIdentity: 'abc123',
      parameterCount: 1331968,
      trainData: { stories: 22175, tokens: 5014130 },
      validationData: null,
      rows: trainingRows(),
      skippedRows: 0,
      rowsTruncated: false,
      ...overrides,
    },
  };
}

// ---- attention ----

/** A fake attention answer for a text split into words: head 0 looks at the first token, head 1 at the previous one, head 2 is spread. */
export function attentionResponse(text: string, block = 0): AttentionResponse {
  const words = text.match(/ ?[^ ]+/g) ?? [];
  const t = words.length;
  const tokens = words.map((w, i) => ({ id: 300 + i, display: w, pieceIndex: i }));
  const make = (head: number, cell: (i: number, j: number) => number) => {
    const weights = Array.from({ length: t }, (_, i) => Array.from({ length: t }, (_, j) => (j <= i ? cell(i, j) : 0)));
    const topPerRow = weights.map((row) => {
      let best = 0;
      row.forEach((w, j) => {
        if (w > row[best]) best = j;
      });
      return { index: best, weight: row[best] };
    });
    const labels = ['first-token', 'previous-token', 'spread'];
    const descriptions = ['mostly attends to the first token', 'mostly attends to the previous token', 'spread over several tokens'];
    return { head, weights, topPerRow, label: labels[head], description: descriptions[head], meanOnFirstToken: head === 0 ? 1 : 0, meanOnPreviousToken: head === 1 ? 1 : 0 };
  };
  return {
    tokenCount: t,
    block,
    blocks: 4,
    headCount: 3,
    tokens,
    heads: t === 0 ? [] : [
      make(0, (i, j) => (j === 0 ? 1 : 0)),
      make(1, (i, j) => (i === 0 ? 1 : j === i - 1 ? 1 : 0)),
      make(2, (i, j) => Math.round(10000 / (i + 1)) / 10000),
    ],
    summaryRule: { firstTokenThreshold: 0.5, previousTokenThreshold: 0.5, text: 'first-token: more than half on the first token; previous-token: more than half on the previous one; spread: neither.' },
  };
}
