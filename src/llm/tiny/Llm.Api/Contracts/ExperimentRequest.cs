namespace Llm.Api.Contracts;

public sealed record ExperimentRequest(string? Text, IReadOnlyList<ModificationDto>? Modifications);
