namespace Llm.Api.Contracts;

public sealed record ModelResponse(
    ModelConfigDto Config,
    string[] Vocabulary,
    IReadOnlyList<ParameterCountDto> Parameters,
    int TotalParameters,
    string WeightsNote,
    CapabilitiesDto Capabilities);
