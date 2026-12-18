namespace Llm.Stories.Trainer.Training;

/// <summary>Learning rate by step: a linear warm-up to the peak, then a cosine decay to
/// <c>peak x minFraction</c> at the last step. It depends only on the step number, so a resumed run
/// needs nothing extra. Steps are 0-based: step 0 uses <c>peak / warmup</c> (not 0, which would waste
/// the first update) and step <c>warmup - 1</c> reaches the peak.</summary>
public sealed class Schedule
{
   private readonly double _peak;
   private readonly int _warmup;
   private readonly int _steps;
   private readonly double _min;

   public Schedule(double peak, int warmupSteps, int totalSteps, double minFraction)
   {
      if (!(peak > 0))
         throw new ArgumentOutOfRangeException(nameof(peak), peak, "The peak learning rate must be above 0.");
      if (totalSteps < 1)
         throw new ArgumentOutOfRangeException(nameof(totalSteps), totalSteps, "At least one step.");
      if (warmupSteps < 0 || warmupSteps > totalSteps)
         throw new ArgumentOutOfRangeException(nameof(warmupSteps), warmupSteps, "Warm-up must be from 0 to the number of steps.");
      if (!(minFraction >= 0 && minFraction <= 1))
         throw new ArgumentOutOfRangeException(nameof(minFraction), minFraction, "The minimum fraction must be from 0 to 1.");

      _peak = peak;
      _warmup = warmupSteps;
      _steps = totalSteps;
      _min = peak * minFraction;
   }

   public double Peak => _peak;

   public double Minimum => _min;

   public double At(int step)
   {
      if (step < 0)
         return _peak * 0;
      if (step < _warmup)
         return _peak * (step + 1) / _warmup;

      var span = Math.Max(1, _steps - 1 - _warmup);
      var progress = Math.Clamp((double)(step - _warmup) / span, 0.0, 1.0);
      return _min + (0.5 * (_peak - _min) * (1 + Math.Cos(Math.PI * progress)));
   }
}
