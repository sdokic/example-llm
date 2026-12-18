namespace Llm.Api.Contracts;

/// <summary>
/// One change for <c>/api/experiment</c>. <c>Kind</c> is <c>ablateHead</c> (uses <c>Head</c>), <c>editWeight</c>
/// (<c>Tensor</c>, <c>Index</c>, <c>Value</c>) or <c>swapToken</c> (<c>Position</c>, <c>Character</c>).
/// </summary>
public sealed record ModificationDto(string? Kind, int? Head, string? Tensor, int? Index, float? Value, int? Position, string? Character);
