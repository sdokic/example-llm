using Llm.Core.Model;

namespace Llm.Trainer.Training;

public sealed record TrainResult(ModelWeights Weights, float TrainingLoss, float ValidationLoss);
