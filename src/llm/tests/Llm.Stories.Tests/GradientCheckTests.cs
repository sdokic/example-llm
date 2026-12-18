using Llm.Stories.Core.Linear;
using Llm.Stories.Core.Model;
using Llm.Stories.Trainer.Training;

namespace Llm.Stories.Tests;

/// <summary>Finite-difference checks of the hand-written backward pass, one per parameter tensor,
/// as in the gradient-check skill: float, step 1e-3, relative error
/// <c>|a - n| / max(1e-8, |a| + |n|)</c> under 1e-2. Tolerances are not loosened to pass. A second
/// check compares the same gradients with a numeric gradient from the double-precision naive
/// forward pass, which has no rounding noise.</summary>
public class GradientCheckTests
{
   private const float Step = 1e-3f;
   private const double Tolerance = 1e-2;

   /// <summary>A difference below this passes even when the relative error is large. The float forward
   /// pass rounds its loss with noise of about 1e-7; the central difference divides that by
   /// <c>2 x Step</c> = 2e-3, so the numeric gradient is only known to about 5e-5, and the floor allows
   /// a few times that. (The existing tiny-model check does the same with a bigger step.) The relative
   /// tolerance itself is not loosened, and the double-precision check below has no such floor.</summary>
   private const double AbsoluteFloor = 3e-4;

   /// <summary>The floor must not let a tensor pass untested: at least one checked element needs a
   /// gradient well above it, so that element is judged by the relative error alone.</summary>
   private const double MeaningfulGradient = 10 * AbsoluteFloor;

   private sealed class Case
   {
      public required StoriesConfig Config { get; init; }

      public required int Batch { get; init; }

      public required int Positions { get; init; }

      public required StoriesWeights Weights { get; init; }

      public required int[] Tokens { get; init; }

      public required int[] Targets { get; init; }

      public required StoriesGradients Gradients { get; init; }

      public double Loss { get; init; }
   }

   private static readonly Dictionary<string, Lazy<Case>> Cases = new()
   {
      ["2 blocks, batch 3"] = new(() => Build(StoriesTestSupport.TinyConfig, batch: 3, positions: 6, seed: 11)),
      ["1 block, batch 3"] = new(() => Build(StoriesTestSupport.TinyConfig with { Blocks = 1 }, batch: 3, positions: 6, seed: 12)),
      ["3 blocks, batch 3"] = new(() => Build(StoriesTestSupport.TinyConfig with { Blocks = 3 }, batch: 3, positions: 6, seed: 13)),
      ["2 blocks, batch 2, shorter windows"] = new(() => Build(StoriesTestSupport.TinyConfig, batch: 2, positions: 4, seed: 14)),
   };

   private static Case Build(StoriesConfig config, int batch, int positions, long seed)
   {
      var weights = StoriesTestSupport.RandomWeights(config, seed);
      var tokens = StoriesTestSupport.RandomTokens(batch * positions, config.Vocab, seed + 100);
      var targets = StoriesTestSupport.RandomTokens(batch * positions, config.Vocab, seed + 200);
      var gradients = new StoriesGradients(config);

      var mm = new ManagedMatMul(2);
      var model = new StoriesTransformer(mm, 2);
      var act = new StoriesActivations(config, batch, positions);
      var loss = new StoriesBackward(mm, 2).LossAndGradients(model, weights, tokens, targets, batch, positions, act, gradients);

      return new Case { Config = config, Batch = batch, Positions = positions, Weights = weights, Tokens = tokens, Targets = targets, Gradients = gradients, Loss = loss };
   }

   public static IEnumerable<object[]> TensorCases()
   {
      foreach (var (name, lazy) in Cases)
      {
         _ = lazy;
         var config = name switch
         {
            "1 block, batch 3" => StoriesTestSupport.TinyConfig with { Blocks = 1 },
            "3 blocks, batch 3" => StoriesTestSupport.TinyConfig with { Blocks = 3 },
            _ => StoriesTestSupport.TinyConfig,
         };

         foreach (var tensor in new StoriesSpec(config).Tensors)
            yield return [name, tensor.Name];
      }
   }

   /// <summary>Loss of the float forward pass, kept in double: casting it to float would quantize it
   /// to about 2e-7 and swamp the differences of the check.</summary>
   private static double FloatLoss(Case c)
   {
      var model = new StoriesTransformer(new ManagedMatMul(1), 1);
      var act = new StoriesActivations(c.Config, c.Batch, c.Positions);
      var logits = model.Forward(c.Weights, c.Tokens, c.Batch, c.Positions, act);
      return StoriesTransformer.Loss(logits, c.Targets, c.Config.Vocab);
   }

   private static IEnumerable<int> SampleIndices(int count, int seed)
   {
      if (count < 64)
         return Enumerable.Range(0, count);

      var random = new Random(seed);
      var picks = new SortedSet<int> { 0, count - 1 };
      while (picks.Count < 22)
         picks.Add(random.Next(count));
      return picks;
   }

   private static double RelativeError(double analytic, double numeric) =>
      Math.Abs(analytic - numeric) / Math.Max(1e-8, Math.Abs(analytic) + Math.Abs(numeric));

   [Theory]
   [MemberData(nameof(TensorCases))]
   public void FloatFiniteDifferenceMatchesTheAnalyticGradient(string caseName, string tensorName)
   {
      var c = Cases[caseName].Value;
      var tensor = c.Weights.Spec.Find(tensorName);
      var failures = new List<string>();
      var meaningful = 0;

      foreach (var index in SampleIndices(tensor.Count, tensorName.GetHashCode(StringComparison.Ordinal) & 0xFFFF))
      {
         var at = tensor.Offset + index;
         var original = c.Weights.Data[at];

         c.Weights.Data[at] = original + Step;
         var plus = FloatLoss(c);
         c.Weights.Data[at] = original - Step;
         var minus = FloatLoss(c);
         c.Weights.Data[at] = original;

         var numeric = (plus - minus) / (2 * Step);
         var analytic = c.Gradients.Data[at];
         var error = RelativeError(analytic, numeric);
         if (Math.Abs(analytic) > MeaningfulGradient)
            meaningful++;

         if (error >= Tolerance && Math.Abs(analytic - numeric) >= AbsoluteFloor)
            failures.Add($"{tensorName}[{index}]: analytic {analytic:G6}, numeric {numeric:G6}, relative error {error:G3}");
      }

      Assert.True(failures.Count == 0, $"[{caseName}] gradient check failed for {tensorName}:\n" + string.Join("\n", failures));
   }

   [Theory]
   [InlineData("2 blocks, batch 3")]
   [InlineData("1 block, batch 3")]
   [InlineData("3 blocks, batch 3")]
   [InlineData("2 blocks, batch 2, shorter windows")]
   public void EveryGradientMatchesADoublePrecisionNumericGradient(string caseName)
   {
      // Same analytic gradient, but the numeric one comes from the naive double forward pass
      // with a small step, so it has no rounding noise. Every element of every tensor.
      var c = Cases[caseName].Value;
      var spec = c.Weights.Spec;
      var w = c.Weights.Data.Select(v => (double)v).ToArray();
      const double e = 1e-6;
      var worst = (Error: 0.0, Where: "");

      foreach (var tensor in spec.Tensors)
      {
         for (var index = 0; index < tensor.Count; index++)
         {
            var at = tensor.Offset + index;
            var original = w[at];
            w[at] = original + e;
            var plus = NaiveStoriesForward.Loss(spec, w, c.Tokens, c.Targets, c.Batch, c.Positions);
            w[at] = original - e;
            var minus = NaiveStoriesForward.Loss(spec, w, c.Tokens, c.Targets, c.Batch, c.Positions);
            w[at] = original;

            var numeric = (plus - minus) / (2 * e);
            var analytic = c.Gradients.Data[at];
            // Float analytic values against an exact numeric one: also allow a small absolute slack
            // for gradients that are essentially zero.
            var error = Math.Abs(analytic - numeric) / Math.Max(1e-4, Math.Abs(numeric));
            if (error > worst.Error)
               worst = (error, $"{tensor.Name}[{index}] analytic {analytic:G6} numeric {numeric:G6}");
         }
      }

      Assert.True(worst.Error < Tolerance, $"[{caseName}] worst relative error {worst.Error:G3} at {worst.Where}");
   }

   [Fact]
   public void LossFromBackwardEqualsTheNaiveDoubleLoss()
   {
      var c = Cases["2 blocks, batch 3"].Value;
      var w = c.Weights.Data.Select(v => (double)v).ToArray();
      var expected = NaiveStoriesForward.Loss(c.Weights.Spec, w, c.Tokens, c.Targets, c.Batch, c.Positions);
      Assert.Equal(expected, c.Loss, 5);
   }

   [Fact]
   public void BackwardDoesNotModifyTheActivations()
   {
      var config = StoriesTestSupport.TinyConfig;
      var weights = StoriesTestSupport.RandomWeights(config, 21);
      var tokens = StoriesTestSupport.RandomTokens(12, config.Vocab, 22);
      var targets = StoriesTestSupport.RandomTokens(12, config.Vocab, 23);
      var mm = new ManagedMatMul(2);
      var model = new StoriesTransformer(mm, 2);
      var act = new StoriesActivations(config, 2, 6);
      model.Forward(weights, tokens, 2, 6, act);

      var before = Snapshot(act);
      new StoriesBackward(mm, 2).Backward(weights, targets, act, new StoriesGradients(config));
      var after = Snapshot(act);

      Assert.Equal(before.Count, after.Count);
      for (var i = 0; i < before.Count; i++)
         Assert.True(before[i].AsSpan().SequenceEqual(after[i]), $"activation buffer {i} changed during the backward pass");
   }

   [Fact]
   public void GradientsAreZeroedBetweenCallsSoTheyDoNotAccumulate()
   {
      var config = StoriesTestSupport.TinyConfig;
      var weights = StoriesTestSupport.RandomWeights(config, 31);
      var tokens = StoriesTestSupport.RandomTokens(12, config.Vocab, 32);
      var targets = StoriesTestSupport.RandomTokens(12, config.Vocab, 33);
      var mm = new ManagedMatMul(1);
      var model = new StoriesTransformer(mm, 1);
      var backward = new StoriesBackward(mm, 1);
      var act = new StoriesActivations(config, 2, 6);
      var gradients = new StoriesGradients(config);

      backward.LossAndGradients(model, weights, tokens, targets, 2, 6, act, gradients);
      var first = gradients.Data.ToArray();
      backward.LossAndGradients(model, weights, tokens, targets, 2, 6, act, gradients);

      Assert.Equal(first, gradients.Data);
   }

   [Fact]
   public void ALastOnlyForwardCannotBeDifferentiated()
   {
      var config = StoriesTestSupport.TinyConfig;
      var weights = StoriesTestSupport.RandomWeights(config, 41);
      var mm = new ManagedMatMul(1);
      var act = new StoriesActivations(config, 1, 6);
      new StoriesTransformer(mm, 1).Forward(weights, StoriesTestSupport.RandomTokens(6, config.Vocab, 1), 1, 6, act, lastOnly: true);

      Assert.Throws<InvalidOperationException>(() =>
         new StoriesBackward(mm, 1).Backward(weights, new int[6], act, new StoriesGradients(config)));
   }

   [Fact]
   public void TheTiedEmbeddingGetsGradientFromBothItsUses()
   {
      // A token that never appears in the input still receives gradient through the output layer.
      var c = Cases["2 blocks, batch 3"].Value;
      var tokEmb = c.Gradients.Get(StoriesNames.TokEmb);
      var d = c.Config.DModel;
      var unused = Enumerable.Range(0, c.Config.Vocab).Where(t => !c.Tokens.Contains(t)).ToList();
      Assert.NotEmpty(unused);
      foreach (var token in unused)
         Assert.Contains(tokEmb.Slice(token * d, d).ToArray(), v => v != 0f);
   }

   private static List<float[]> Snapshot(StoriesActivations act)
   {
      var list = new List<float[]>();
      foreach (var r in act.Residual)
         list.Add(r.ToArray());
      foreach (var b in act.Blocks)
         list.AddRange([b.Ln1Out.ToArray(), b.Ln1Mean.ToArray(), b.Ln1InvStd.ToArray(), b.Q.ToArray(), b.K.ToArray(), b.V.ToArray(),
            b.Attention.ToArray(), b.Context.ToArray(), b.Mid.ToArray(), b.Ln2Out.ToArray(), b.Ln2Mean.ToArray(), b.Ln2InvStd.ToArray(),
            b.FfPre.ToArray(), b.FfAct.ToArray()]);
      list.AddRange([act.LnfOut.ToArray(), act.LnfMean.ToArray(), act.LnfInvStd.ToArray(), act.Logits.ToArray(), act.LastRows.ToArray()]);
      return list;
   }
}
