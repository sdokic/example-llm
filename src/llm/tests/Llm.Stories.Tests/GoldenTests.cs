using System.Text.Json;
using Llm.Stories.Core.Linear;
using Llm.Stories.Core.Model;

namespace Llm.Stories.Tests;

/// <summary>Forward pass against checked-in reference vectors (from the pure-Python float64 script
/// <c>tests/reference/export_stories_golden.py</c>) and against a naive second implementation.</summary>
public class GoldenTests
{
   private const double Tolerance = 1e-5;

   private static readonly JsonDocument Golden = JsonDocument.Parse(
      File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Golden", "stories-forward-golden.json")));

   private static StoriesConfig GoldenConfig()
   {
      var c = Golden.RootElement.GetProperty("config");
      return new StoriesConfig(c.GetProperty("blocks").GetInt32(), c.GetProperty("dModel").GetInt32(), c.GetProperty("heads").GetInt32(),
         c.GetProperty("feedForward").GetInt32(), c.GetProperty("context").GetInt32(), c.GetProperty("vocab").GetInt32());
   }

   public static IEnumerable<object[]> GoldenCases() =>
      Enumerable.Range(0, Golden.RootElement.GetProperty("cases").GetArrayLength()).Select(i => new object[] { i });

   [Theory]
   [MemberData(nameof(GoldenCases))]
   public void ForwardMatchesTheCheckedInVectors(int caseIndex)
   {
      var config = GoldenConfig();
      var weights = StoriesTestSupport.FormulaWeights(config);
      var testCase = Golden.RootElement.GetProperty("cases")[caseIndex];
      var tokens = testCase.GetProperty("tokens").EnumerateArray().Select(t => t.GetInt32()).ToArray();

      var model = new StoriesTransformer(new ManagedMatMul(1), 1);
      var act = new StoriesActivations(config, 1, tokens.Length);
      var logits = model.Forward(weights, tokens, 1, tokens.Length, act).ToArray();

      var expectedLogits = testCase.GetProperty("logits");
      var expectedProbs = testCase.GetProperty("probabilities");
      for (var i = 0; i < tokens.Length; i++)
      {
         var row = logits.AsSpan(i * config.Vocab, config.Vocab).ToArray().Select(v => (double)v).ToArray();
         var probs = NaiveStoriesForward.Softmax(row);
         for (var v = 0; v < config.Vocab; v++)
         {
            Assert.True(Math.Abs(row[v] - expectedLogits[i][v].GetDouble()) < Tolerance, $"logit [{i},{v}]: {row[v]} vs {expectedLogits[i][v].GetDouble()}");
            Assert.True(Math.Abs(probs[v] - expectedProbs[i][v].GetDouble()) < Tolerance, $"probability [{i},{v}]");
         }
      }
   }

   [Fact]
   public void GoldenVectorsAreNotTrivial()
   {
      // Guards the reference file: logits must vary across positions and tokens.
      var logits = Golden.RootElement.GetProperty("cases")[0].GetProperty("logits");
      var values = logits.EnumerateArray().SelectMany(r => r.EnumerateArray().Select(v => v.GetDouble())).ToArray();
      Assert.True(values.Max() - values.Min() > 0.1);
      Assert.True(values.Distinct().Count() > values.Length / 2);
   }

   [Theory]
   [InlineData(1, 6)]
   [InlineData(3, 6)]
   [InlineData(3, 4)]
   [InlineData(2, 1)]
   public void ForwardMatchesTheNaiveDoubleImplementationOnRandomWeights(int batch, int positions)
   {
      var config = StoriesTestSupport.TinyConfig with { Blocks = 3 };
      var weights = StoriesTestSupport.RandomWeights(config, 77);
      var tokens = StoriesTestSupport.RandomTokens(batch * positions, config.Vocab, 78);
      var w = weights.Data.Select(v => (double)v).ToArray();

      var model = new StoriesTransformer(new ManagedMatMul(2), 2);
      var act = new StoriesActivations(config, batch, positions);
      var logits = model.Forward(weights, tokens, batch, positions, act).ToArray();

      for (var window = 0; window < batch; window++)
      {
         var expected = NaiveStoriesForward.Logits(weights.Spec, w, tokens[(window * positions)..((window + 1) * positions)]);
         for (var i = 0; i < positions; i++)
            for (var v = 0; v < config.Vocab; v++)
               Assert.True(Math.Abs(logits[(((window * positions) + i) * config.Vocab) + v] - expected[i][v]) < 1e-4,
                  $"window {window}, position {i}, token {v}");
      }
   }

   [Fact]
   public void LastOnlyEqualsTheLastRowOfEachWindowOfTheFullResult()
   {
      var config = StoriesTestSupport.TinyConfig;
      var weights = StoriesTestSupport.RandomWeights(config, 5);
      const int batch = 3, positions = 5;
      var tokens = StoriesTestSupport.RandomTokens(batch * positions, config.Vocab, 6);
      var model = new StoriesTransformer(new ManagedMatMul(1), 1);

      var full = model.Forward(weights, tokens, batch, positions, new StoriesActivations(config, batch, positions)).ToArray();
      var act = new StoriesActivations(config, batch, positions);
      var last = model.Forward(weights, tokens, batch, positions, act, lastOnly: true).ToArray();

      Assert.Equal(batch * config.Vocab, last.Length);
      Assert.Equal(batch, act.LogitRows);
      for (var w = 0; w < batch; w++)
         Assert.Equal(full.AsSpan((((w * positions) + positions - 1) * config.Vocab), config.Vocab).ToArray(), last.AsSpan(w * config.Vocab, config.Vocab).ToArray());
   }

   [Fact]
   public void EachWindowOfABatchGivesTheSameResultAsRunningItAlone()
   {
      var config = StoriesTestSupport.TinyConfig;
      var weights = StoriesTestSupport.RandomWeights(config, 8);
      const int batch = 3, positions = 6;
      var tokens = StoriesTestSupport.RandomTokens(batch * positions, config.Vocab, 9);
      var model = new StoriesTransformer(new ManagedMatMul(1), 1);

      var together = model.Forward(weights, tokens, batch, positions, new StoriesActivations(config, batch, positions)).ToArray();
      for (var w = 0; w < batch; w++)
      {
         var alone = model.Forward(weights, tokens.AsSpan(w * positions, positions), 1, positions, new StoriesActivations(config, 1, positions)).ToArray();
         for (var i = 0; i < alone.Length; i++)
            Assert.True(Math.Abs(alone[i] - together[(w * positions * config.Vocab) + i]) < 1e-6);
      }
   }

   [Fact]
   public void ABufferCanBeReusedForShorterRuns()
   {
      var config = StoriesTestSupport.TinyConfig;
      var weights = StoriesTestSupport.RandomWeights(config, 10);
      var model = new StoriesTransformer(new ManagedMatMul(1), 1);
      var big = new StoriesActivations(config, 3, 6);
      var tokens = StoriesTestSupport.RandomTokens(12, config.Vocab, 11);

      model.Forward(weights, StoriesTestSupport.RandomTokens(18, config.Vocab, 12), 3, 6, big);
      var reused = model.Forward(weights, tokens, 2, 6, big).ToArray();
      var fresh = model.Forward(weights, tokens, 2, 6, new StoriesActivations(config, 2, 6)).ToArray();

      Assert.Equal(fresh, reused);
   }

   [Fact]
   public void BadInputsAreRejected()
   {
      var config = StoriesTestSupport.TinyConfig;
      var weights = StoriesTestSupport.RandomWeights(config, 1);
      var model = new StoriesTransformer(new ManagedMatMul(1), 1);
      var act = new StoriesActivations(config, 2, 6);

      Assert.Throws<ArgumentOutOfRangeException>(() => model.Forward(weights, new int[7], 1, 7, act));       // longer than the buffer and the context
      Assert.Throws<ArgumentOutOfRangeException>(() => model.Forward(weights, new int[18], 3, 6, act));      // more windows than the buffer
      Assert.Throws<ArgumentException>(() => model.Forward(weights, new int[5], 1, 6, act));                 // wrong token count
      Assert.Throws<ArgumentOutOfRangeException>(() => model.Forward(weights, [0, 1, 2, 3, 4, config.Vocab], 1, 6, act));
      Assert.Throws<ArgumentOutOfRangeException>(() => model.Forward(weights, [0, 1, 2, 3, 4, -1], 1, 6, act));
      Assert.Throws<ArgumentException>(() => model.Forward(weights, new int[6], 1, 6, new StoriesActivations(config with { Blocks = 1 }, 1, 6)));
      Assert.Throws<ArgumentOutOfRangeException>(() => new StoriesActivations(config, 1, 7));
   }
}
