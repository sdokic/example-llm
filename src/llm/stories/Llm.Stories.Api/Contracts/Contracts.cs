namespace Llm.Stories.Api.Contracts;

// ---- status and model ----

public sealed record ProblemDto(string Code, string Message);

public sealed record StatusModelDto(string TokenizerIdentity, int ParameterCount, long WeightsBytes, long TokenizerBytes);

public sealed record StatusResponse(bool Available, IReadOnlyList<ProblemDto> Problems, IReadOnlyList<string> HowToFix, StatusModelDto? Model);

public sealed record NumberLimitDto(double Min, double Max, bool Integer, bool MinExclusive, double? Default);

public sealed record GenerationLimitsDto(
   NumberLimitDto Temperature,
   NumberLimitDto TopK,
   NumberLimitDto MaxTokens,
   NumberLimitDto Seed,
   NumberLimitDto Candidates,
   int MaxPromptChars);

public sealed record TokenizeLimitsDto(int MaxTextChars);

public sealed record VocabularyLimitsDto(NumberLimitDto PageSize, int MaxQueryChars);

public sealed record NextLimitsDto(NumberLimitDto Candidates, NumberLimitDto Temperature, NumberLimitDto TopK, NumberLimitDto Seed, int MaxTextChars);

public sealed record CopyCheckLimitsDto(int MaxTextChars, NumberLimitDto WindowChars);

public sealed record CapabilitiesDto(GenerationLimitsDto Generation, TokenizeLimitsDto Tokenize, VocabularyLimitsDto Vocabulary, NextLimitsDto Next, CopyCheckLimitsDto CopyCheck);

public sealed record StoriesConfigDto(int Blocks, int DModel, int Heads, int HeadSize, int FeedForward, int Context, int Vocab);

public sealed record TensorInfoDto(string Name, int[] Shape, int Count);

public sealed record ParametersDto(int Total, IReadOnlyList<TensorInfoDto> Tensors);

public sealed record TokenizerSummaryDto(int VocabSize, int EndId, string Identity);

public sealed record ModelResponse(
   StoriesConfigDto Config,
   ParametersDto Parameters,
   TokenizerSummaryDto Tokenizer,
   CapabilitiesDto Capabilities,
   IReadOnlyList<string> Notices);

// ---- tokenize ----

public sealed record TokenizeRequest(string? Text);

public sealed record TokenDto(int Id, string Display, int ByteLength, bool IsEnd, int PieceIndex, int[] Bytes, string Kind);

public sealed record TokenizeResponse(
   IReadOnlyList<TokenDto> Tokens,
   int Characters,
   int TokenCount,
   double CharactersPerToken,
   string Decoded);

// ---- vocabulary ----

public sealed record VocabularyItemDto(int Id, string Display, int ByteLength, bool IsEnd, int? Left, int? Right, int[] Bytes, string Kind);

public sealed record VocabularyResponse(int Total, int Offset, int Limit, IReadOnlyList<VocabularyItemDto> Items);

// ---- generate ----

public sealed record GenerateRequest(string? Prompt, float? Temperature, int? TopK, long? Seed, int? MaxTokens, int? Candidates);

public sealed record PromptTokenDto(int Id, string Display);

public sealed record CandidateDto(int TokenId, string Display, double Probability, bool KeptByTopK);

public sealed record GenerateStartedDto(string Type, int TotalSteps, int ContextLength, IReadOnlyList<PromptTokenDto> PromptTokens);

public sealed record GenerateStepDto(
   string Type,
   int Step,
   int TokenId,
   string Display,
   string Text,
   double Probability,
   double SampledProbability,
   int ContextStart,
   IReadOnlyList<CandidateDto> Candidates);

public sealed record GenerateCompletedDto(string Type, int GeneratedTokens, string FinishReason, string Text);

public sealed record GenerateErrorDto(string Type, string Code, string Message);

// ---- decode ----

public sealed record DecodeRequest(int[]? TokenIds);

/// <summary>The text of a token sequence. <c>PendingBytes</c> counts bytes of a character that is not complete at the end.</summary>
public sealed record DecodeResponse(string Text, int PendingBytes);

// ---- next token ----

public sealed record NextDrawRequest(long? Seed);

/// <summary><c>PickedTokenIds</c> are tokens appended after the encoded text (a candidate that is part of a
/// longer character cannot be put back as text). <c>Draw</c> asks for one draw with a seed.</summary>
public sealed record NextRequest(string? Text, float? Temperature, int? TopK, int? Candidates, int[]? PickedTokenIds, NextDrawRequest? Draw);

public sealed record NextCandidateDto(int TokenId, string Display, double Probability, bool KeptByTopK, double SampledProbability, int[] Bytes);

public sealed record NextDrawnDto(int TokenId, string Display, double Probability, double SampledProbability, int[] Bytes);

/// <summary>The distribution of the token after the text and the picked tokens. When a draw was requested,
/// <c>Drawn</c> is the token drawn from this distribution and <c>TextSoFar</c> already includes it.
/// <c>PendingBytes</c> counts bytes of a character that is not complete yet (they are not in <c>TextSoFar</c>).</summary>
public sealed record NextResponse(
   int PromptTokens,
   int ContextStart,
   IReadOnlyList<NextCandidateDto> Candidates,
   double OtherProbability,
   double EntropyBits,
   int KeptCount,
   string TextSoFar,
   int PendingBytes,
   NextDrawnDto? Drawn);

// ---- training run (case 030) ----

public sealed record TrainingOptionsDto(
   long Seed,
   int Steps,
   int Batch,
   double LearningRate,
   int WarmupSteps,
   double MinLearningRateFraction,
   double Beta1,
   double Beta2,
   double Epsilon,
   double ClipNorm,
   int EvalEvery,
   int EvalWindows);

/// <summary>One report of the run. <c>ValidationLoss</c> is null at steps where it was not measured.</summary>
public sealed record TrainingRowDto(int Step, double LearningRate, double TrainLoss, double GradNorm, double TokensPerSecond, double ElapsedSeconds, double? ValidationLoss);

/// <summary>Counts of one token file (from its <c>.tokens.json</c>), or null fields when not recorded.</summary>
public sealed record TokenFileDto(int? Stories, long? Tokens);

public sealed record TrainingRunDto(
   StoriesConfigDto Config,
   TrainingOptionsDto Options,
   int Step,
   int TokensPerStep,
   long TokensSeen,
   double InitialValidationLoss,
   double FinalValidationLoss,
   double LastTrainLoss,
   double UniformLoss,
   double InitialPerplexity,
   double FinalPerplexity,
   double UniformPerplexity,
   double ElapsedSeconds,
   string TokenizerIdentity,
   int ParameterCount,
   TokenFileDto? TrainData,
   TokenFileDto? ValidationData,
   IReadOnlyList<TrainingRowDto> Rows,
   int SkippedRows,
   bool RowsTruncated);

/// <summary>When the files of the run exist, <c>Run</c> is filled. Otherwise <c>Available</c> is false,
/// <c>ReasonCode</c> and <c>Reason</c> say why, and <c>HowToFix</c> lists the commands that make the files.</summary>
public sealed record TrainingRunResponse(bool Available, string? ReasonCode, string? Reason, IReadOnlyList<string> HowToFix, TrainingRunDto? Run);

// ---- attention (case 031) ----

/// <summary><c>Block</c> is 0-based (default 0). <c>Heads</c> are 0-based head indices (default: all).</summary>
public sealed record AttentionRequest(string? Text, int? Block, int[]? Heads);

public sealed record AttentionTokenDto(int Id, string Display, int PieceIndex);

/// <summary>The token a row attends to most, and how much.</summary>
public sealed record AttentionTopDto(int Index, double Weight);

/// <summary><c>Weights</c> is <c>[tokens][tokens]</c>, rounded to 5 decimals: row i is how much token i attends to each
/// token; every value above the diagonal is exactly 0. <c>Label</c> and <c>Description</c> are the rough summary of the head.</summary>
public sealed record AttentionHeadDto(
   int Head,
   double[][] Weights,
   IReadOnlyList<AttentionTopDto> TopPerRow,
   string Label,
   string Description,
   double MeanOnFirstToken,
   double MeanOnPreviousToken);

public sealed record AttentionRuleDto(double FirstTokenThreshold, double PreviousTokenThreshold, string Text);

public sealed record AttentionResponse(
   int TokenCount,
   int Block,
   int Blocks,
   int HeadCount,
   IReadOnlyList<AttentionTokenDto> Tokens,
   IReadOnlyList<AttentionHeadDto> Heads,
   AttentionRuleDto SummaryRule);

// ---- copy check (case 030) ----

public sealed record CopyCheckRequest(string? Text, int? WindowChars);

/// <summary>Ranges count UTF-16 code units (the unit of a JavaScript string index).</summary>
public sealed record CopiedRangeDto(int Start, int Length);

public sealed record CopyCheckResponse(
   int TextLength,
   int WindowChars,
   int Windows,
   int MatchingWindows,
   int LongestPassage,
   string LongestPassageText,
   IReadOnlyList<CopiedRangeDto> CopiedRanges);
