namespace Llm.Api.Contracts;

/// <summary>
/// Request for the <c>Train</c> hub method. Every field is optional; a missing field takes the default of
/// <c>TrainOptions.Default</c> (and <c>ReportEvery</c> 50).
/// </summary>
public sealed record TrainRequest(
    long? Seed, int? Steps, float? LearningRate, int? BatchSize, double? AnyStartFraction, int? ReportEvery);
