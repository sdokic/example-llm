using Llm.Stories.Core.Training;
using Llm.Stories.Core.Model;
using Llm.Stories.Trainer.Training;

namespace Llm.Stories.Tests;

public class OptimizerTests
{
   private static readonly StoriesConfig Config = StoriesTestSupport.TinyConfig;

   // ---- Adam ----

   [Fact]
   public void FirstAdamStepsMatchHandComputedValues()
   {
      // A constant gradient g = 0.5: step 1 has m = 0.05, v = 0.00025, mHat = 0.5, vHat = 0.25, so the
      // update is lr * 0.5 / (0.5 + 1e-8), which is lr to within 2e-8 relative. Step 2 gives the same.
      var weights = new StoriesWeights(Config);
      var gradients = new StoriesGradients(Config);
      Array.Fill(gradients.Data, 0.5f);
      var adam = new StoriesAdam(weights.Data.Length);

      adam.Step(weights, gradients, 0.01);
      Assert.Equal(-0.01f, weights.Data[0], 6);
      Assert.Equal(0.05f, adam.FirstMoment[0], 6);
      Assert.Equal(0.00025f, adam.SecondMoment[0], 7);
      Assert.Equal(1, adam.Steps);

      adam.Step(weights, gradients, 0.01);
      Assert.Equal(-0.02f, weights.Data[0], 6);
      Assert.Equal(0.095f, adam.FirstMoment[0], 6);
      Assert.Equal(2, adam.Steps);
   }

   [Fact]
   public void AdamMovesAgainstTheGradientAndSkipsZeroGradients()
   {
      var weights = new StoriesWeights(Config);
      Array.Fill(weights.Data, 1f);
      var gradients = new StoriesGradients(Config);
      gradients.Data[0] = 2f;
      gradients.Data[1] = -2f;
      var adam = new StoriesAdam(weights.Data.Length);

      adam.Step(weights, gradients, 0.1);

      Assert.True(weights.Data[0] < 1f);
      Assert.True(weights.Data[1] > 1f);
      Assert.Equal(1f, weights.Data[2]);
   }

   [Fact]
   public void AdamUsesTheLearningRateOfEachStep()
   {
      var gradients = new StoriesGradients(Config);
      Array.Fill(gradients.Data, 1f);

      var a = new StoriesWeights(Config);
      new StoriesAdam(a.Data.Length).Step(a, gradients, 0.001);
      var b = new StoriesWeights(Config);
      new StoriesAdam(b.Data.Length).Step(b, gradients, 0.002);

      Assert.Equal(2 * a.Data[0], b.Data[0], 6);
   }

   [Fact]
   public void AdamStateCanBeSavedAndRestoredToContinueIdentically()
   {
      var gradients = new StoriesGradients(Config);
      var random = new Random(1);
      for (var i = 0; i < gradients.Data.Length; i++)
         gradients.Data[i] = (float)random.NextDouble() - 0.5f;

      var straight = new StoriesWeights(Config);
      var straightAdam = new StoriesAdam(straight.Data.Length);
      for (var s = 0; s < 6; s++)
         straightAdam.Step(straight, gradients, 0.01);

      var halfWeights = new StoriesWeights(Config);
      var half = new StoriesAdam(halfWeights.Data.Length);
      for (var s = 0; s < 3; s++)
         half.Step(halfWeights, gradients, 0.01);

      var resumedWeights = halfWeights.Clone();
      var resumed = new StoriesAdam(resumedWeights.Data.Length);
      half.FirstMoment.CopyTo(resumed.FirstMoment, 0);
      half.SecondMoment.CopyTo(resumed.SecondMoment, 0);
      resumed.Steps = half.Steps;
      for (var s = 3; s < 6; s++)
         resumed.Step(resumedWeights, gradients, 0.01);

      Assert.True(straight.Data.AsSpan().SequenceEqual(resumedWeights.Data));
   }

   [Fact]
   public void AdamRejectsBadInput()
   {
      var weights = new StoriesWeights(Config);
      var gradients = new StoriesGradients(Config);
      var adam = new StoriesAdam(weights.Data.Length);

      Assert.Throws<ArgumentOutOfRangeException>(() => adam.Step(weights, gradients, -0.1));
      Assert.Throws<ArgumentOutOfRangeException>(() => adam.Step(weights, gradients, double.NaN));
      Assert.Throws<ArgumentException>(() => new StoriesAdam(5).Step(weights, gradients, 0.1));
      Assert.Throws<ArgumentOutOfRangeException>(() => new StoriesAdam(0));
   }

   // ---- Schedule ----

   [Fact]
   public void WarmUpStartsAtAFractionOfThePeakAndReachesItAtTheEnd()
   {
      var schedule = new Schedule(peak: 0.01, warmupSteps: 10, totalSteps: 100, minFraction: 0.1);

      Assert.Equal(0.001, schedule.At(0), 12);
      Assert.Equal(0.01, schedule.At(9), 12);
      Assert.Equal(0.01, schedule.At(10), 12);
      for (var s = 1; s < 10; s++)
         Assert.True(schedule.At(s) > schedule.At(s - 1));
   }

   [Fact]
   public void CosineDecayHitsTheMidpointAndEndsAtTheMinimum()
   {
      // 103 steps with 2 of warm-up: decay runs over steps 2..102, span 100, midpoint step 52.
      var schedule = new Schedule(0.01, 2, 103, 0.1);

      Assert.Equal((0.01 + 0.001) / 2, schedule.At(52), 12);
      Assert.Equal(0.001, schedule.At(102), 12);
      Assert.Equal(0.001, schedule.Minimum, 12);
      for (var s = 3; s < 103; s++)
         Assert.True(schedule.At(s) <= schedule.At(s - 1) + 1e-15);
   }

   [Fact]
   public void StepsOutsideTheRangeAreHandled()
   {
      var schedule = new Schedule(0.01, 5, 50, 0.1);
      Assert.Equal(0.001, schedule.At(50), 12);   // past the end stays at the minimum
      Assert.Equal(0.001, schedule.At(10_000), 12);
      Assert.Equal(0.0, schedule.At(-1));
   }

   [Fact]
   public void NoWarmUpStartsAtThePeakAndAZeroFractionDecaysToZero()
   {
      var schedule = new Schedule(0.01, 0, 20, 0.0);
      Assert.Equal(0.01, schedule.At(0), 12);
      Assert.Equal(0.0, schedule.At(19), 12);

      Assert.Equal(0.01, new Schedule(0.01, 0, 1, 0.1).At(0), 12);   // a single step
   }

   [Fact]
   public void ScheduleRejectsBadArguments()
   {
      Assert.Throws<ArgumentOutOfRangeException>(() => new Schedule(0, 1, 10, 0.1));
      Assert.Throws<ArgumentOutOfRangeException>(() => new Schedule(0.01, 11, 10, 0.1));
      Assert.Throws<ArgumentOutOfRangeException>(() => new Schedule(0.01, -1, 10, 0.1));
      Assert.Throws<ArgumentOutOfRangeException>(() => new Schedule(0.01, 1, 0, 0.1));
      Assert.Throws<ArgumentOutOfRangeException>(() => new Schedule(0.01, 1, 10, 1.5));
   }

   // ---- Gradient clip ----

   [Fact]
   public void ClipScalesToTheMaximumNormAndKeepsTheDirection()
   {
      var gradients = new StoriesGradients(Config);
      gradients.Data[0] = 6f;
      gradients.Data[1] = 8f;   // norm 10

      var norm = GradientClip.Apply(gradients, 1.0);

      Assert.Equal(10.0, norm, 6);
      Assert.Equal(1.0, gradients.GlobalNorm(), 5);
      Assert.Equal(0.6f, gradients.Data[0], 5);
      Assert.Equal(0.8f, gradients.Data[1], 5);
   }

   [Fact]
   public void ClipLeavesSmallGradientsAndCanBeTurnedOff()
   {
      var gradients = new StoriesGradients(Config);
      gradients.Data[0] = 0.3f;
      gradients.Data[1] = 0.4f;
      Assert.Equal(0.5, GradientClip.Apply(gradients, 1.0), 6);
      Assert.Equal(0.3f, gradients.Data[0]);

      gradients.Data[0] = 60f;
      Assert.True(GradientClip.Apply(gradients, 0) > 59);
      Assert.Equal(60f, gradients.Data[0]);   // 0 = off
   }

   [Fact]
   public void ClipReportsANonFiniteNormWithoutChangingAnything()
   {
      var gradients = new StoriesGradients(Config);
      gradients.Data[0] = float.NaN;
      gradients.Data[1] = 5f;

      Assert.True(double.IsNaN(GradientClip.Apply(gradients, 1.0)));
      Assert.Equal(5f, gradients.Data[1]);
   }

   // ---- Options ----

   [Fact]
   public void OptionsReportEveryProblemTogether()
   {
      var options = new TrainOptions { Steps = 0, Batch = 0, LearningRate = -1, Beta1 = 1, Beta2 = 2, Epsilon = 0, ClipNorm = -1, LogEvery = 0, EvalEvery = 0, EvalWindows = 0, CheckpointMinutes = 0, MaxMinutes = -3, MinLearningRateFraction = 2 };

      var problems = string.Join(" ", options.Problems());
      foreach (var field in new[] { "steps", "batch", "learning rate", "beta1", "beta2", "epsilon", "clip norm", "log-every", "eval-every", "eval windows", "checkpoint minutes", "max minutes", "min learning rate fraction" })
         Assert.Contains(field, problems);
      Assert.Empty(new TrainOptions().Problems());
   }

   [Fact]
   public void WarmUpDefaultsToFivePercentOfTheSteps()
   {
      Assert.Equal(200, new TrainOptions { Steps = 4000 }.ResolvedWarmupSteps);
      Assert.Equal(1, new TrainOptions { Steps = 5 }.ResolvedWarmupSteps);
      Assert.Equal(7, new TrainOptions { Steps = 4000, WarmupSteps = 7 }.ResolvedWarmupSteps);
      Assert.Contains("warm-up", string.Join(" ", new TrainOptions { Steps = 10, WarmupSteps = 11 }.Problems()));
   }

   [Fact]
   public void OnlyMathOptionsDecideWhetherACheckpointFits()
   {
      var a = new TrainOptions();
      Assert.Empty(a.MathDifferences(a with { LogEvery = 7, EvalEvery = 9, EvalWindows = 3, CheckpointMinutes = 1, MaxMinutes = 5 }));

      var differences = a.MathDifferences(a with { Seed = 1, LearningRate = 0.5, Steps = 10, Batch = 2, ClipNorm = 3 });
      Assert.Equal(6, differences.Count);   // steps also moves the default warm-up (5% of the steps)
      Assert.Contains(differences, d => d.StartsWith("seed", StringComparison.Ordinal));
   }
}
