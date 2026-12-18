namespace Llm.Api.Contracts;

/// <summary>
/// A training window for <c>/api/backward</c>: 2 to context length + 1 characters. All but the last are the input,
/// and each position's target is the character after it. <c>Nudge</c> is optional.
/// </summary>
public sealed record BackwardRequest(string? Text, NudgeRequest? Nudge);

/// <summary>One weight value to change on a temporary copy: tensor name, flat row-major index and step (default from capabilities).</summary>
public sealed record NudgeRequest(string? Tensor, int? Index, float? Step);
