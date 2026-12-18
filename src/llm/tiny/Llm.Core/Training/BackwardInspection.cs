using Llm.Core.Model;
using Llm.Core.Tensors;

namespace Llm.Core.Training;

/// <summary>The loss of one position: the input token, the target that follows it, the probability given to the target, and -log of it.</summary>
public sealed record PositionResult(int Position, int InputToken, int Target, float TargetProbability, float Loss);

/// <summary>
/// Everything about one training window: forward trace, per-position and mean loss, and the gradients of the mean loss.
/// <see cref="TargetIndicators"/> has one row per position with 1 at the target and 0 elsewhere (so dLogits = (probability - indicator) / positions).
/// </summary>
public sealed record BackwardInspection(
   int[] Window,
   int[] Input,
   int[] Targets,
   ForwardTrace Forward,
   IReadOnlyList<PositionResult> Positions,
   Tensor TargetIndicators,
   float MeanLoss,
   BackwardTrace ActivationGradients,
   ModelGradients ParameterGradients);

/// <summary>
/// A one-weight change on a temporary copy, and what the gradient predicted for it.
/// <c>ActualDelta</c> is the change the float value really got (<c>NewValue - OldValue</c>), which can differ from <c>RequestedStep</c> by rounding.
/// </summary>
public sealed record NudgeResult(
   string Tensor,
   int Index,
   float RequestedStep,
   float OldValue,
   float NewValue,
   float ActualDelta,
   float Gradient,
   double LossBefore,
   double LossAfter,
   double PredictedChange,
   double ActualChange);
