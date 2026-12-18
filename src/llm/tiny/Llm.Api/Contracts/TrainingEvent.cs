namespace Llm.Api.Contracts;

/// <summary>
/// One event of a training run. <c>Type</c> is <c>started</c>, <c>progress</c> or <c>completed</c>; fields that do not apply to
/// the type are null. <c>Tensors</c> has the same shape as <c>/api/weights</c>.
/// </summary>
public sealed record TrainingEvent(
    string Type,
    int? Step,
    int? TotalSteps,
    int? ParameterCount,
    int? TrainingSentences,
    int? ValidationSentences,
    float? UniformLoss,
    float? BatchLoss,
    float? TrainingLoss,
    float? ValidationLoss,
    string? Sample,
    IReadOnlyList<TensorDto>? Tensors)
{
    public const string Started = "started";
    public const string Progress = "progress";
    public const string Completed = "completed";
}
