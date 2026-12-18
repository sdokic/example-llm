namespace Llm.Api.Contracts;

/// <summary>
/// The loss and gradients of one training window. <c>Forward</c> is the forward pass over the input (all but the last character).
/// Gradients are those of the mean loss over all positions, named and shaped like the forward trace (<c>ActivationGradients</c>)
/// and like <c>/api/weights</c> (<c>ParameterGradients</c>).
/// </summary>
public sealed record BackwardResponse(
    int[] Tokens,
    string[] TokenTexts,
    int[] Targets,
    IReadOnlyList<BackwardPositionDto> Positions,
    float MeanLoss,
    ForwardResponse Forward,
    IReadOnlyList<TensorDto> ActivationGradients,
    IReadOnlyList<TensorDto> ParameterGradients,
    NudgeResponse? Nudge);

/// <summary>
/// One predicted position: the input so far (<c>Prefix</c>), the target, the probability given to it and its loss.
/// <c>TargetIndicator</c> has one value per vocabulary entry, 1 at the target.
/// </summary>
public sealed record BackwardPositionDto(
    int Position,
    string Prefix,
    int Target,
    string TargetText,
    float TargetProbability,
    float Loss,
    float[] TargetIndicator);

/// <summary>
/// The effect of one changed weight. <c>ActualDelta</c> is the change the float value really got; <c>PredictedChange</c> is
/// <c>Gradient * Step</c> and <c>ActualChange</c> is <c>LossAfter - LossBefore</c>.
/// </summary>
public sealed record NudgeResponse(
    string Tensor,
    int Index,
    float Step,
    float OldValue,
    float NewValue,
    float ActualDelta,
    float Gradient,
    double LossBefore,
    double LossAfter,
    double PredictedChange,
    double ActualChange);
