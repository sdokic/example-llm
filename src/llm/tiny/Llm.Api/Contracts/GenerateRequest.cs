namespace Llm.Api.Contracts;

/// <summary>
/// <c>StreamVersion</c> omitted or 1 selects the step-only stream; 2 selects the lifecycle stream
/// (started, step, completed or error records).
/// </summary>
public sealed record GenerateRequest(string? Prompt, float? Temperature, int? TopK, long? Seed, int? Steps, int? StreamVersion = null);
