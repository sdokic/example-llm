namespace Llm.Trainer.Training;

/// <param name="Seed">Seeds both the random initialization and the choice of training windows.</param>
/// <param name="Steps">Number of optimizer steps.</param>
/// <param name="LearningRate">Adam learning rate.</param>
/// <param name="BatchSize">Windows per step.</param>
/// <param name="ClipNorm">Gradients are scaled down when their global norm is above this.</param>
/// <param name="LogEvery">Progress is reported every this many steps, and at the last step.</param>
/// <param name="AnyStartFraction">Share of training windows that start at any position
/// instead of a sentence start (0 to 1).</param>
public sealed record TrainOptions(long Seed, int Steps, float LearningRate, int BatchSize, float ClipNorm, int LogEvery, double AnyStartFraction = 0)
{
   public static TrainOptions Default { get; } = new(42, 6000, 0.01f, 16, 1.0f, 100, 0.8);
}
