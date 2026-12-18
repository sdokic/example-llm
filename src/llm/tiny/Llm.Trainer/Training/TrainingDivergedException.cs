namespace Llm.Trainer.Training;

/// <summary>
/// Thrown when a loss or a gradient is not a finite number.
/// The weights at that point are not usable.
/// </summary>
public sealed class TrainingDivergedException(int step, string message) : Exception(message)
{
   public int Step { get; } = step;
}
