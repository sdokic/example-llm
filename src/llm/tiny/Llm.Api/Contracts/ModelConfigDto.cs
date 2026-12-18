namespace Llm.Api.Contracts;

public sealed record ModelConfigDto(int VocabSize, int DModel, int ContextLength, int Heads, int HeadSize, int FeedForward);
