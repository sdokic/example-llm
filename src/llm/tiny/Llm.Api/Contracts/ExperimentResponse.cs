namespace Llm.Api.Contracts;

/// <summary>The unmodified run and the modified run, both in the <c>/api/forward</c> shape. Nothing on the server is changed.</summary>
public sealed record ExperimentResponse(ForwardResponse Baseline, ForwardResponse Modified);
