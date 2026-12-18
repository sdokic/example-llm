using System.Diagnostics;
using Llm.Stories.Core.Linear;
using Llm.Stories.Core.Model;
using Llm.Stories.Trainer.Training;
using Xunit.Abstractions;

namespace Llm.Stories.Tests;

/// <summary>Measures the memory of a training batch at the config chosen in case 022 and prints it.</summary>
public class MemoryTests(ITestOutputHelper output)
{
   private static readonly StoriesConfig Config = StoriesConfig.Default;
   private const int Batch = 16;
   private const int Positions = 128;

   [Fact]
   public void ActivationsForABatchFitComfortablyTogetherWithWeightsGradientsAndAdam()
   {
      var spec = new StoriesSpec(Config);
      var weightBytes = 4L * spec.Total;

      GC.Collect();
      var before = GC.GetTotalMemory(forceFullCollection: true);
      var act = new StoriesActivations(Config, Batch, Positions);
      var after = GC.GetTotalMemory(forceFullCollection: true);

      var measured = after - before;
      output.WriteLine($"config: {Config}");
      output.WriteLine($"parameters: {spec.Total:N0}");
      output.WriteLine($"activations ({Batch} windows x {Positions} tokens): estimate {act.Bytes / 1048576.0:F1} MiB, measured {measured / 1048576.0:F1} MiB");
      GC.KeepAlive(act);

      // The estimate formula and the real allocation agree.
      Assert.InRange(measured, act.Bytes * 0.98, act.Bytes * 1.02);

      // Weights + gradients + Adam (two moments) + activations; the backward work buffers are added in the next test.
      var total = (4 * weightBytes) + act.Bytes;
      output.WriteLine($"weights {weightBytes / 1048576.0:F1} MiB, gradients {weightBytes / 1048576.0:F1} MiB, Adam {2 * weightBytes / 1048576.0:F1} MiB");
      output.WriteLine($"weights + gradients + Adam + activations: {total / 1048576.0:F1} MiB");
      Assert.True(total < 1L << 30, $"{total} bytes is more than the 1 GiB bound");
   }

   [Fact]
   public void ARealTrainingStepAtThisConfigRunsAndTheWorkBuffersAreCounted()
   {
      var weights = StoriesWeights.CreateRandom(Config, 1);
      var tokens = StoriesTestSupport.RandomTokens(Batch * Positions, Config.Vocab, 2);
      var targets = StoriesTestSupport.RandomTokens(Batch * Positions, Config.Vocab, 3);

      var mm = MatMulFactory.Create();
      var act = new StoriesActivations(Config, Batch, Positions);
      var gradients = new StoriesGradients(Config);
      var backward = new StoriesBackward(mm);
      var watch = Stopwatch.StartNew();
      var loss = backward.LossAndGradients(new StoriesTransformer(mm), weights, tokens, targets, Batch, Positions, act, gradients);
      watch.Stop();

      // The first step includes JIT and library start-up; time a few more for the notes.
      var steady = Stopwatch.StartNew();
      const int timedSteps = 3;
      for (var i = 0; i < timedSteps; i++)
         backward.LossAndGradients(new StoriesTransformer(mm), weights, tokens, targets, Batch, Positions, act, gradients);
      steady.Stop();
      var secondsPerStep = steady.Elapsed.TotalSeconds / timedSteps;
      output.WriteLine($"steady state: {secondsPerStep:F2} s per step, {Batch * Positions / secondsPerStep:F0} tokens per second (forward + backward, no optimizer)");

      var weightBytes = 4L * weights.Spec.Total;
      var total = (4 * weightBytes) + act.Bytes + backward.WorkBytes;
      output.WriteLine($"one step (forward + backward) with {mm.Name}: {watch.Elapsed.TotalSeconds:F2} s, loss {loss:F4} (uniform guess: {Math.Log(Config.Vocab):F4})");
      output.WriteLine($"backward work buffers {backward.WorkBytes / 1048576.0:F1} MiB; everything together {total / 1048576.0:F1} MiB");
      output.WriteLine($"process peak working set so far: {Process.GetCurrentProcess().PeakWorkingSet64 / 1048576.0:F0} MiB");

      Assert.True(total < 1L << 30);
      Assert.True(double.IsFinite(loss));
      // Small random weights predict almost uniformly, so the loss starts near ln(vocabulary).
      Assert.InRange(loss, Math.Log(Config.Vocab) - 0.5, Math.Log(Config.Vocab) + 0.5);
      Assert.True(gradients.GlobalNorm() > 0);
   }
}
