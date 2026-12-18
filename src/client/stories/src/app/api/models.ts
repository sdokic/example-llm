// Contracts of Llm.Stories.Api (case 026). The client only renders what these carry.

export interface NumberLimit {
  min: number;
  max: number;
  integer: boolean;
  minExclusive: boolean;
  default: number | null;
}

export interface GenerationLimits {
  temperature: NumberLimit;
  topK: NumberLimit;
  maxTokens: NumberLimit;
  seed: NumberLimit;
  candidates: NumberLimit;
  maxPromptChars: number;
}

export interface StoriesConfig {
  blocks: number;
  dModel: number;
  heads: number;
  headSize: number;
  feedForward: number;
  context: number;
  vocab: number;
}

export interface StoriesModel {
  config: StoriesConfig;
  parameters: { total: number; tensors: { name: string; shape: number[]; count: number }[] };
  tokenizer: { vocabSize: number; endId: number; identity: string };
  capabilities: {
    generation: GenerationLimits;
    tokenize: { maxTextChars: number };
    vocabulary: { pageSize: NumberLimit; maxQueryChars: number };
    copyCheck: { maxTextChars: number; windowChars: NumberLimit };
    next: { candidates: NumberLimit; temperature: NumberLimit; topK: NumberLimit; seed: NumberLimit; maxTextChars: number };
  };
  notices: string[];
}

export interface Problem {
  code: string;
  message: string;
}

export interface StoriesStatus {
  available: boolean;
  problems: Problem[];
  howToFix: string[];
}

export interface GenerateRequest {
  prompt: string;
  temperature: number;
  topK: number;
  seed: number;
  maxTokens: number;
  candidates: number;
}

export interface PromptToken {
  id: number;
  display: string;
}

export interface StartedEvent {
  type: 'started';
  totalSteps: number;
  contextLength: number;
  /** The tokens the prompt became (just the end token for an empty prompt). */
  promptTokens: PromptToken[];
}

/** One of the most likely tokens at a step. `probability` is over the whole vocabulary after temperature. */
export interface StepCandidate {
  tokenId: number;
  display: string;
  probability: number;
  keptByTopK: boolean;
}

export interface StepEvent {
  type: 'step';
  step: number;
  tokenId: number;
  display: string;
  text: string;
  /** Probability of the chosen token over the whole vocabulary after temperature. */
  probability: number;
  /** Probability the draw used (after top-k and renormalization). */
  sampledProbability: number;
  /** Index of the first token the model saw at this step. */
  contextStart: number;
  candidates: StepCandidate[];
}

export interface CompletedEvent {
  type: 'completed';
  generatedTokens: number;
  finishReason: 'endOfStory' | 'length';
  text: string;
}

export interface ErrorEvent {
  type: 'error';
  code: string;
  message: string;
}

export type GenerateEvent = StartedEvent | StepEvent | CompletedEvent | ErrorEvent;

// ---- tokens (case 028) ----

export type TokenKind = 'byte' | 'merge' | 'end';

export interface TokenInfo {
  id: number;
  display: string;
  byteLength: number;
  isEnd: boolean;
  /** Which pre-split piece (word, number, punctuation run, whitespace run) the token belongs to. */
  pieceIndex: number;
  bytes: number[];
  kind: TokenKind;
}

export interface TokenizeResponse {
  tokens: TokenInfo[];
  characters: number;
  tokenCount: number;
  charactersPerToken: number;
  decoded: string;
}

export interface VocabularyItem {
  id: number;
  display: string;
  byteLength: number;
  isEnd: boolean;
  left: number | null;
  right: number | null;
  bytes: number[];
  kind: TokenKind;
}

export interface VocabularyResponse {
  total: number;
  offset: number;
  limit: number;
  items: VocabularyItem[];
}

export interface VocabularyQuery {
  offset: number;
  limit: number;
  query: string;
}

// ---- next token and decode (case 029) ----

export interface NextRequest {
  text: string;
  temperature: number;
  topK: number;
  candidates: number;
  pickedTokenIds: number[];
  draw?: { seed: number };
}

export interface NextCandidate {
  tokenId: number;
  display: string;
  probability: number;
  keptByTopK: boolean;
  /** Probability the draw uses after top-k and renormalization; 0 when excluded. */
  sampledProbability: number;
  bytes: number[];
}

export interface NextDrawn {
  tokenId: number;
  display: string;
  probability: number;
  sampledProbability: number;
  bytes: number[];
}

export interface NextResponse {
  promptTokens: number;
  contextStart: number;
  candidates: NextCandidate[];
  otherProbability: number;
  entropyBits: number;
  keptCount: number;
  textSoFar: string;
  pendingBytes: number;
  drawn: NextDrawn | null;
}

export interface DecodeResponse {
  text: string;
  pendingBytes: number;
}

// ---- training run and copy check (case 030) ----

export interface TrainingOptions {
  seed: number;
  steps: number;
  batch: number;
  learningRate: number;
  warmupSteps: number;
  minLearningRateFraction: number;
  beta1: number;
  beta2: number;
  epsilon: number;
  clipNorm: number;
  evalEvery: number;
  evalWindows: number;
}

export interface TrainingRow {
  step: number;
  learningRate: number;
  trainLoss: number;
  gradNorm: number;
  tokensPerSecond: number;
  elapsedSeconds: number;
  /** Null at steps where the validation loss was not measured. */
  validationLoss: number | null;
}

export interface TokenFileInfo {
  stories: number | null;
  tokens: number | null;
}

export interface TrainingRun {
  config: StoriesConfig;
  options: TrainingOptions;
  step: number;
  tokensPerStep: number;
  tokensSeen: number;
  initialValidationLoss: number;
  finalValidationLoss: number;
  lastTrainLoss: number;
  /** ln of the vocabulary size: the loss of a model that guesses at random. */
  uniformLoss: number;
  initialPerplexity: number;
  finalPerplexity: number;
  uniformPerplexity: number;
  elapsedSeconds: number;
  tokenizerIdentity: string;
  parameterCount: number;
  trainData: TokenFileInfo | null;
  validationData: TokenFileInfo | null;
  rows: TrainingRow[];
  skippedRows: number;
  rowsTruncated: boolean;
}

export interface TrainingRunResponse {
  available: boolean;
  reasonCode: string | null;
  reason: string | null;
  howToFix: string[];
  run: TrainingRun | null;
}

export interface CopiedRange {
  start: number;
  length: number;
}

export interface CopyCheckResponse {
  textLength: number;
  windowChars: number;
  windows: number;
  matchingWindows: number;
  longestPassage: number;
  longestPassageText: string;
  /** Merged, sorted ranges in UTF-16 code units (the unit of a JavaScript string index). */
  copiedRanges: CopiedRange[];
}

// ---- attention (case 031) ----

export interface AttentionToken {
  id: number;
  display: string;
  pieceIndex: number;
}

export interface AttentionTop {
  index: number;
  weight: number;
}

export interface AttentionHead {
  head: number;
  /** [tokens][tokens], rounded to 4 decimals; every value above the diagonal is 0. */
  weights: number[][];
  topPerRow: AttentionTop[];
  label: string;
  description: string;
  meanOnFirstToken: number;
  meanOnPreviousToken: number;
}

export interface AttentionResponse {
  tokenCount: number;
  block: number;
  blocks: number;
  headCount: number;
  tokens: AttentionToken[];
  heads: AttentionHead[];
  summaryRule: { firstTokenThreshold: number; previousTokenThreshold: number; text: string };
}
