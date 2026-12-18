using Llm.Api.Contracts;
using Llm.Trainer.Training;

namespace Llm.Api.Model;

/// <summary>
/// The one definition of request limits and omitted-field defaults. Validators read these values and
/// <c>GET /api/model</c> publishes them, so the client never keeps a second copy.
/// </summary>
public static class RequestLimits
{
    public const float MaxTemperature = 2f;
    public const float DefaultTemperature = 1f;
    public const int DefaultGenerateSteps = 16;
    public const int MaxGenerateSteps = 64;
    public const long DefaultGenerateSeed = 0;

    public const int MinTrainSteps = 1;
    public const int MaxTrainSteps = 20000;
    public const int MinBatchSize = 1;
    public const int MaxBatchSize = 64;
    public const int MinReportEvery = 10;
    public const int MaxReportEvery = 1000;
    public const int DefaultReportEvery = 50;

    public const int MaxModifications = 8;

    /// <summary>A training window needs at least one input and one target character.</summary>
    public const int MinBackwardTextLength = 2;

    public const float MaxNudgeStep = 1f;
    public const float DefaultNudgeStep = -0.001f;

    /// <summary>The input is at most the context length, plus one final target character.</summary>
    public static int MaxBackwardTextLength(int contextLength) => contextLength + 1;

    public static CapabilitiesDto Capabilities(int vocabSize, int contextLength)
    {
        var d = TrainOptions.Default;
        return new CapabilitiesDto(
            new GenerationLimitsDto(
                new NumberLimitDto(0, MaxTemperature, false, false, DefaultTemperature),
                new NumberLimitDto(1, vocabSize, true, false, null),
                new NumberLimitDto(1, MaxGenerateSteps, true, false, DefaultGenerateSteps),
                DefaultGenerateSeed),
            new TrainingLimitsDto(
                new NumberLimitDto(MinTrainSteps, MaxTrainSteps, true, false, d.Steps),
                new NumberLimitDto(0, 1, false, true, d.LearningRate),
                new NumberLimitDto(MinBatchSize, MaxBatchSize, true, false, d.BatchSize),
                new NumberLimitDto(0, 1, false, false, d.AnyStartFraction),
                new NumberLimitDto(MinReportEvery, MaxReportEvery, true, false, DefaultReportEvery),
                d.Seed),
            new ExperimentLimitsDto(MaxModifications),
            new BackwardLimitsDto(
                MinBackwardTextLength,
                MaxBackwardTextLength(contextLength),
                new NumberLimitDto(-MaxNudgeStep, MaxNudgeStep, false, false, DefaultNudgeStep),
                true));
    }
}
