namespace Llm.Api.Contracts;

/// <summary>
/// One event of the <c>TrainLive</c> stream. <c>Type</c> is <c>started</c>, <c>progress</c>, <c>snapshot</c> or <c>completed</c>;
/// fields that do not apply to the type are null. Progress carries losses only. A snapshot carries the sample and the tensors
/// (same shape as <c>/api/weights</c>) of one captured model state, with its own <c>Step</c>. The stream is the latest available
/// state, not a history: intermediate progress and snapshots can be replaced by newer ones when the consumer is slow.
/// </summary>
public sealed record LiveTrainingEvent(
    string Type,
    int? Step,
    long? ElapsedMs,
    int? TotalSteps,
    int? ParameterCount,
    int? TrainingSentences,
    int? ValidationSentences,
    float? UniformLoss,
    int? ReportEvery,
    int? SnapshotMinSteps,
    int? SnapshotMinSeconds,
    float? BatchLoss,
    float? TrainingLoss,
    float? ValidationLoss,
    string? Sample,
    IReadOnlyList<TensorDto>? Tensors,
    bool? Final)
{
    public const string Started = "started";
    public const string Progress = "progress";
    public const string Snapshot = "snapshot";
    public const string Completed = "completed";

    public static LiveTrainingEvent ProgressOf(int step, long elapsedMs, float batch, float training, float validation) =>
        new(Progress, step, elapsedMs, null, null, null, null, null, null, null, null, batch, training, validation, null, null, null);

    public static LiveTrainingEvent SnapshotOf(int step, long elapsedMs, string sample, IReadOnlyList<TensorDto> tensors, bool final) =>
        new(Snapshot, step, elapsedMs, null, null, null, null, null, null, null, null, null, null, null, sample, tensors, final);

    public static LiveTrainingEvent CompletedOf(int step, long elapsedMs, float training, float validation) =>
        new(Completed, step, elapsedMs, null, null, null, null, null, null, null, null, null, training, validation, null, null, null);
}
