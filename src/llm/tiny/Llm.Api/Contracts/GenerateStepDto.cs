namespace Llm.Api.Contracts;

public sealed record GenerateStepDto(int Step, int Token, string Text, float[] Probabilities, int ContextStart);
