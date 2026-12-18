namespace Llm.Api.Contracts;

public sealed record ParameterCountDto(string Name, int[] Shape, int Count);
