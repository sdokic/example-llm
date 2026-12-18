// Mirrors src/llm/tiny/Llm.Api/Contracts/Dtos.cs (camelCase JSON). Keep in sync with the server.

export interface ModelConfig {
  readonly vocabSize: number;
  readonly dModel: number;
  readonly contextLength: number;
  readonly heads: number;
  readonly headSize: number;
  readonly feedForward: number;
}

export interface ParameterCount {
  readonly name: string;
  readonly shape: readonly number[];
  readonly count: number;
}

export interface ModelInfo {
  readonly config: ModelConfig;
  readonly vocabulary: readonly string[];
  readonly parameters: readonly ParameterCount[];
  readonly totalParameters: number;
  readonly weightsNote: string;
  readonly capabilities: Capabilities;
}

/** One numeric request field, as the server validates it. `default` null means no value (top-k: no limit). */
export interface NumberLimit {
  readonly min: number;
  readonly max: number;
  readonly integer: boolean;
  /** True when the value must be above `min`, not just at least `min`. */
  readonly minExclusive: boolean;
  readonly default: number | null;
}

export interface Capabilities {
  readonly generation: {
    readonly temperature: NumberLimit;
    readonly topK: NumberLimit;
    readonly steps: NumberLimit;
    readonly defaultSeed: number;
  };
  readonly training: {
    readonly steps: NumberLimit;
    readonly learningRate: NumberLimit;
    readonly batchSize: NumberLimit;
    readonly anyStartFraction: NumberLimit;
    readonly reportEvery: NumberLimit;
    readonly defaultSeed: number;
  };
  readonly experiment: { readonly maxModifications: number };
  readonly backward: BackwardLimits;
}

/** Limits of POST /api/backward: window length range, nudge step range and default, and whether a step of 0 is rejected. */
export interface BackwardLimits {
  readonly minTextLength: number;
  readonly maxTextLength: number;
  readonly step: NumberLimit;
  readonly stepNonZero: boolean;
}

export interface NamedTensor {
  readonly name: string;
  readonly shape: readonly number[];
  readonly values: readonly number[];
}

export interface WeightsResponse {
  readonly tensors: readonly NamedTensor[];
}

export interface ForwardResponse {
  readonly tokens: readonly number[];
  readonly tokenTexts: readonly string[];
  readonly trace: readonly NamedTensor[];
}

export interface GenerateRequest {
  readonly prompt: string;
  readonly temperature?: number;
  readonly topK?: number;
  readonly seed?: number;
  readonly steps?: number;
  /** 1 is the step-only stream; 2 adds started, completed and error records. */
  readonly streamVersion?: 1 | 2;
}

export interface GenerateStep {
  readonly step: number;
  readonly token: number;
  readonly text: string;
  readonly probabilities: readonly number[];
  readonly contextStart: number;
}

/** The records of a version 2 generation stream (case 014). A run ends with exactly one completed or error record. */
export interface GenerateStarted {
  readonly type: 'started';
  readonly streamVersion: 2;
  readonly totalSteps: number;
  readonly contextLength: number;
}
export interface GenerateStepEvent extends GenerateStep {
  readonly type: 'step';
}
export interface GenerateCompleted {
  readonly type: 'completed';
  readonly generatedSteps: number;
  readonly finishReason: 'steps';
}
export interface GenerateErrorEvent {
  readonly type: 'error';
  readonly code: string;
  readonly message: string;
}
export type GenerateEvent = GenerateStarted | GenerateStepEvent | GenerateCompleted | GenerateErrorEvent;

/** One change for POST /api/experiment. The field names match the server's ModificationDto. */
export type Modification =
  | { readonly kind: 'ablateHead'; readonly head: number }
  | { readonly kind: 'editWeight'; readonly tensor: string; readonly index: number; readonly value: number }
  | { readonly kind: 'swapToken'; readonly position: number; readonly character: string };

export interface ExperimentResponse {
  readonly baseline: ForwardResponse;
  readonly modified: ForwardResponse;
}

/** Request for the training hub (src/llm/tiny/Llm.Api/Contracts/TrainingDtos.cs). Missing fields take the server's defaults. */
export interface TrainRequest {
  readonly seed?: number;
  readonly steps?: number;
  readonly learningRate?: number;
}

export interface TrainingStarted {
  readonly type: 'started';
  readonly totalSteps: number;
  readonly parameterCount: number;
  readonly trainingSentences: number;
  readonly validationSentences: number;
  readonly uniformLoss: number;
}

export interface TrainingProgress {
  readonly type: 'progress';
  readonly step: number;
  readonly batchLoss: number;
  readonly trainingLoss: number;
  readonly validationLoss: number;
  readonly sample: string;
  readonly tensors: readonly NamedTensor[];
}

export interface TrainingCompleted {
  readonly type: 'completed';
  readonly step: number;
  readonly trainingLoss: number;
  readonly validationLoss: number;
}

/** One event of a training run, narrowed by `type`. Fields that do not apply are absent or null. */
export type TrainingEvent = TrainingStarted | TrainingProgress | TrainingCompleted;

/**
 * Events of the `TrainLive` stream (case 015, src/llm/tiny/Llm.Api/Contracts/LiveTrainingEvent.cs). Progress carries losses only.
 * A snapshot carries the sample and the weights of one captured model state, with its own step. Intermediate events can be
 * replaced by newer ones on the server, so the stream is the latest available state and not a history of every step.
 */
export interface LiveStarted {
  readonly type: 'started';
  readonly totalSteps: number;
  readonly parameterCount: number;
  readonly trainingSentences: number;
  readonly validationSentences: number;
  readonly uniformLoss: number;
  readonly reportEvery: number;
  readonly snapshotMinSteps: number;
  readonly snapshotMinSeconds: number;
}

export interface LiveProgress {
  readonly type: 'progress';
  readonly step: number;
  readonly elapsedMs: number;
  readonly batchLoss: number;
  readonly trainingLoss: number;
  readonly validationLoss: number;
}

export interface LiveSnapshot {
  readonly type: 'snapshot';
  readonly step: number;
  readonly elapsedMs: number;
  readonly sample: string;
  readonly tensors: readonly NamedTensor[];
  readonly final: boolean;
}

export interface LiveCompleted {
  readonly type: 'completed';
  readonly step: number;
  readonly elapsedMs: number;
  readonly trainingLoss: number;
  readonly validationLoss: number;
}

export type LiveTrainingEvent = LiveStarted | LiveProgress | LiveSnapshot | LiveCompleted;

/** Local connection notices of the client. They are not server events: `connecting` before the hub opens, `connected` once it is open. */
export interface ConnectionNotice {
  readonly type: 'connecting' | 'connected';
}

/** What the training service emits: connection notices first, then the server's live events. */
export type TrainingStreamItem = ConnectionNotice | LiveTrainingEvent;

/** Body of POST /api/backward: a training window and, optionally, one weight value to nudge. */
export interface BackwardRequest {
  readonly text: string;
  readonly nudge?: { readonly tensor: string; readonly index: number; readonly step?: number } | null;
}

/** One predicted position of the window: the input so far, the target, its probability and loss. */
export interface BackwardPosition {
  readonly position: number;
  readonly prefix: string;
  readonly target: number;
  readonly targetText: string;
  readonly targetProbability: number;
  readonly loss: number;
  /** One value per vocabulary entry, 1 at the target. */
  readonly targetIndicator: readonly number[];
}

/** One changed weight on a temporary server copy, with the gradient's prediction next to what happened. */
export interface NudgeResult {
  readonly tensor: string;
  readonly index: number;
  readonly step: number;
  readonly oldValue: number;
  readonly newValue: number;
  /** The change the float value really got. It can differ from `step` by rounding. */
  readonly actualDelta: number;
  readonly gradient: number;
  readonly lossBefore: number;
  readonly lossAfter: number;
  /** gradient times step. */
  readonly predictedChange: number;
  /** lossAfter minus lossBefore. */
  readonly actualChange: number;
}

export interface BackwardResponse {
  /** The whole window, including the last character, which is only a target. */
  readonly tokens: readonly number[];
  readonly tokenTexts: readonly string[];
  readonly targets: readonly number[];
  readonly positions: readonly BackwardPosition[];
  readonly meanLoss: number;
  /** The forward pass over the input (all but the last character). */
  readonly forward: ForwardResponse;
  /** Gradient of the mean loss for each forward trace entry, same names and shapes. */
  readonly activationGradients: readonly NamedTensor[];
  /** Gradient of the mean loss for each parameter, same names and shapes as /api/weights. */
  readonly parameterGradients: readonly NamedTensor[];
  readonly nudge: NudgeResult | null;
}
