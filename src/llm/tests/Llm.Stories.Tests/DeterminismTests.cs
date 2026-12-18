using Llm.Stories.Core.Linear;
using Llm.Stories.Core.Model;
using Llm.Stories.Trainer.Training;

namespace Llm.Stories.Tests;

/// <summary>Case 025 relies on exact resume, so forward and backward must not depend on the number of threads.
/// The managed multiply is used: each output value is summed in a fixed order by one thread.</summary>
public class DeterminismTests
{
   // Big enough that the matrix products and the attention loops really run on several threads.
   private static readonly StoriesConfig Config = new(Blocks: 2, DModel: 64, Heads: 4, FeedForward: 256, Context: 32, Vocab: 100);

   private static (double Loss, float[] Logits, float[] Gradients) Run(int threads)
   {
      var weights = StoriesTestSupport.RandomWeights(Config, 5, std: 0.1);
      const int batch = 4, positions = 32;
      var tokens = StoriesTestSupport.RandomTokens(batch * positions, Config.Vocab, 6);
      var targets = StoriesTestSupport.RandomTokens(batch * positions, Config.Vocab, 7);

      var mm = new ManagedMatMul(threads);
      var model = new StoriesTransformer(mm, threads);
      var act = new StoriesActivations(Config, batch, positions);
      var gradients = new StoriesGradients(Config);
      var loss = new StoriesBackward(mm, threads).LossAndGradients(model, weights, tokens, targets, batch, positions, act, gradients);
      return (loss, act.Logits.AsSpan(0, batch * positions * Config.Vocab).ToArray(), gradients.Data.ToArray());
   }

   [Fact]
   public void ForwardAndBackwardAreBitIdenticalWithOneAndManyThreads()
   {
      var one = Run(1);

      foreach (var threads in new[] { 2, 4, 8 })
      {
         var many = Run(threads);
         Assert.Equal(one.Loss, many.Loss);
         Assert.True(one.Logits.AsSpan().SequenceEqual(many.Logits), $"logits differ with {threads} threads");
         Assert.True(one.Gradients.AsSpan().SequenceEqual(many.Gradients), $"gradients differ with {threads} threads");
      }
   }

   [Fact]
   public void RepeatedRunsAreBitIdentical()
   {
      var a = Run(4);
      var b = Run(4);
      Assert.Equal(a.Loss, b.Loss);
      Assert.True(a.Gradients.AsSpan().SequenceEqual(b.Gradients));
   }

   [Fact]
   public void GradientsAreNotAllZeroSoTheComparisonMeansSomething()
   {
      Assert.True(Run(1).Gradients.Count(g => g != 0f) > 1000);
   }
}
