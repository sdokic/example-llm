namespace Llm.Api.Contracts;

public sealed record ForwardResponse(int[] Tokens, string[] TokenTexts, IReadOnlyList<TensorDto> Trace);
