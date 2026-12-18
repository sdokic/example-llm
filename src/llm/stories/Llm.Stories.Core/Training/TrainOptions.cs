using System.Globalization;
using Llm.Stories.Core.Model;

namespace Llm.Stories.Core.Training;

/// <summary>Everything that shapes a training run. Recorded in every checkpoint and in the README.</summary>
public sealed record TrainOptions
{
   public long Seed { get; init; } = 42;

   /// <summary>Total optimizer steps (the schedule is defined over this many).</summary>
   public int Steps { get; init; } = 4000;

   /// <summary>Windows per step; every window is <c>context + 1</c> tokens.</summary>
   public int Batch { get; init; } = 16;

   /// <summary>Peak learning rate, reached at the end of the warm-up.</summary>
   public double LearningRate { get; init; } = 3e-3;

   /// <summary>Warm-up steps; <see langword="null"/> means 5% of the steps (at least 1).</summary>
   public int? WarmupSteps { get; init; }

   /// <summary>The learning rate decays to this fraction of the peak at the last step.</summary>
   public double MinLearningRateFraction { get; init; } = 0.1;

   public double Beta1 { get; init; } = 0.9;

   public double Beta2 { get; init; } = 0.999;

   public double Epsilon { get; init; } = 1e-8;

   /// <summary>Global gradient-norm clip; 0 turns clipping off.</summary>
   public double ClipNorm { get; init; } = 1.0;

   // Reporting and housekeeping: these never change the numbers of the run.
   public int LogEvery { get; init; } = 50;

   public int EvalEvery { get; init; } = 250;

   public int EvalWindows { get; init; } = 64;

   public double CheckpointMinutes { get; init; } = 5;

   public double? MaxMinutes { get; init; }

   public int ResolvedWarmupSteps => WarmupSteps ?? Math.Max(1, Steps / 20);

   /// <summary>Every problem, each naming its field. Empty when the options are valid.</summary>
   public IReadOnlyList<string> Problems(StoriesConfig? config = null)
   {
      var problems = new List<string>();
      if (Steps < 1)
         problems.Add($"steps must be at least 1 (was {Steps}).");
      if (Batch < 1)
         problems.Add($"batch must be at least 1 (was {Batch}).");
      if (!(LearningRate > 0) || !double.IsFinite(LearningRate))
         problems.Add($"learning rate must be a positive number (was {Fmt(LearningRate)}).");
      if (WarmupSteps is < 0 || ResolvedWarmupSteps > Steps)
         problems.Add($"warm-up steps must be from 0 to the number of steps (was {ResolvedWarmupSteps}, steps {Steps}).");
      if (!(MinLearningRateFraction >= 0 && MinLearningRateFraction <= 1))
         problems.Add($"min learning rate fraction must be from 0 to 1 (was {Fmt(MinLearningRateFraction)}).");
      if (!(Beta1 >= 0 && Beta1 < 1))
         problems.Add($"beta1 must be from 0 up to but not including 1 (was {Fmt(Beta1)}).");
      if (!(Beta2 >= 0 && Beta2 < 1))
         problems.Add($"beta2 must be from 0 up to but not including 1 (was {Fmt(Beta2)}).");
      if (!(Epsilon > 0))
         problems.Add($"epsilon must be above 0 (was {Fmt(Epsilon)}).");
      if (!(ClipNorm >= 0) || !double.IsFinite(ClipNorm))
         problems.Add($"clip norm must be 0 (off) or above (was {Fmt(ClipNorm)}).");
      if (LogEvery < 1)
         problems.Add($"log-every must be at least 1 (was {LogEvery}).");
      if (EvalEvery < 1)
         problems.Add($"eval-every must be at least 1 (was {EvalEvery}).");
      if (EvalWindows < 1)
         problems.Add($"eval windows must be at least 1 (was {EvalWindows}).");
      if (!(CheckpointMinutes > 0))
         problems.Add($"checkpoint minutes must be above 0 (was {Fmt(CheckpointMinutes)}).");
      if (MaxMinutes is <= 0)
         problems.Add($"max minutes must be above 0 (was {Fmt(MaxMinutes.Value)}).");
      _ = config;
      return problems;
   }

   /// <summary>The fields that change the numbers of a run. A checkpoint can only be resumed with
   /// options that agree on all of them. Returns a description of each difference.</summary>
   public IReadOnlyList<string> MathDifferences(TrainOptions other)
   {
      var differences = new List<string>();
      void Check<T>(string name, T mine, T theirs)
      {
         if (!EqualityComparer<T>.Default.Equals(mine, theirs))
            differences.Add($"{name}: checkpoint has {theirs}, command has {mine}");
      }

      Check("seed", Seed, other.Seed);
      Check("steps", Steps, other.Steps);
      Check("batch", Batch, other.Batch);
      Check("learning rate", LearningRate, other.LearningRate);
      Check("warm-up steps", ResolvedWarmupSteps, other.ResolvedWarmupSteps);
      Check("min learning rate fraction", MinLearningRateFraction, other.MinLearningRateFraction);
      Check("beta1", Beta1, other.Beta1);
      Check("beta2", Beta2, other.Beta2);
      Check("epsilon", Epsilon, other.Epsilon);
      Check("clip norm", ClipNorm, other.ClipNorm);
      return differences;
   }

   private static string Fmt(double value) => value.ToString("R", CultureInfo.InvariantCulture);
}
