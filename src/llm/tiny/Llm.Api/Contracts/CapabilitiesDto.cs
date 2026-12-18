namespace Llm.Api.Contracts;

/// <summary>
/// One numeric request field. <c>Default</c> is what the server uses when the field is omitted
/// (null means "no value", which for top-k means no limit). <c>MinExclusive</c> makes the lower bound a value the field must exceed.
/// </summary>
public sealed record NumberLimitDto(double Min, double Max, bool Integer, bool MinExclusive, double? Default);

public sealed record GenerationLimitsDto(NumberLimitDto Temperature, NumberLimitDto TopK, NumberLimitDto Steps, long DefaultSeed);

public sealed record TrainingLimitsDto(
    NumberLimitDto Steps,
    NumberLimitDto LearningRate,
    NumberLimitDto BatchSize,
    NumberLimitDto AnyStartFraction,
    NumberLimitDto ReportEvery,
    long DefaultSeed);

public sealed record ExperimentLimitsDto(int MaxModifications);

/// <summary>
/// Limits of <c>/api/backward</c>: the text length range (context length + 1 at most), the nudge step range and default,
/// and <c>StepNonZero</c>, which says a step of exactly 0 is rejected.
/// </summary>
public sealed record BackwardLimitsDto(int MinTextLength, int MaxTextLength, NumberLimitDto Step, bool StepNonZero);

/// <summary>Request limits and omitted-field defaults, taken from the same definitions the validators use.</summary>
public sealed record CapabilitiesDto(GenerationLimitsDto Generation, TrainingLimitsDto Training, ExperimentLimitsDto Experiment, BackwardLimitsDto Backward);
