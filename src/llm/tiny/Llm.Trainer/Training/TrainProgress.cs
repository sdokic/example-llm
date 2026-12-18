using Llm.Core.Model;

namespace Llm.Trainer.Training;

/// <summary>
/// Progress at one reported step.
/// <paramref name="TrainingLoss"/> and <paramref name="ValidationLoss"/> are over the whole training
/// and validation windows. <paramref name="BatchLoss"/> is the loss of the last batch
/// (at step 0 there is no batch yet, so it equals the training loss).
/// <paramref name="Weights"/> are the live weights: the loop keeps changing them after the callback
/// returns, so a consumer that keeps them must copy them.
/// </summary>
public sealed record TrainProgress(int Step, float BatchLoss, float TrainingLoss, float ValidationLoss, ModelWeights Weights);
