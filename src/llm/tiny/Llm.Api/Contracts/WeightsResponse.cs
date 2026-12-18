namespace Llm.Api.Contracts;

public sealed record WeightsResponse(IReadOnlyList<TensorDto> Tensors);
