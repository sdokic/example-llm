using Llm.Stories.Core.Linear;
using Llm.Stories.Core.Model;
using Llm.Stories.Core.Sampling;
using Llm.Stories.Core.Tokenization;

namespace Llm.Stories.Tests;

public class GenerationTests
{
   private static readonly StoriesConfig Config = new(Blocks: 1, DModel: 16, Heads: 2, FeedForward: 32, Context: 8, Vocab: 257);

   private static readonly BpeTokenizer Tokenizer = new([]);

   private static StoriesWeights RandomWeights(long seed = 3) => StoriesTestSupport.RandomWeights(Config, seed, std: 0.5);

   private static StoriesSampler Sampler(int threads = 1) => new(new StoriesTransformer(new ManagedMatMul(threads), threads), Tokenizer);

   [Fact]
   public void TheSameSeedGivesTheSameTextAndAnotherSeedDiffers()
   {
      var weights = RandomWeights();
      var options = new GenerationOptions(Temperature: 1.0f, TopK: 0, Seed: 5, MaxTokens: 60);

      var a = Sampler().Generate(weights, "Once upon", options);
      var b = Sampler().Generate(weights, "Once upon", options);
      var c = Sampler().Generate(weights, "Once upon", options with { Seed = 6 });

      Assert.Equal(a.Ids, b.Ids);
      Assert.Equal(a.Text, b.Text);
      Assert.NotEqual(a.Ids, c.Ids);
   }

   [Fact]
   public void ThreadCountDoesNotChangeTheText()
   {
      var weights = RandomWeights();
      var options = new GenerationOptions(1.0f, 20, 9, 40);
      Assert.Equal(Sampler(1).Generate(weights, "abc", options).Ids, Sampler(8).Generate(weights, "abc", options).Ids);
   }

   [Fact]
   public void GenerationStopsAtTheTokenLimit()
   {
      // Make the end token impossible (a very negative end embedding with a positive final bias), so only the limit can stop it.
      var weights = RandomWeights();
      weights.Get(StoriesNames.LnFBias).Fill(1f);
      weights.Get(StoriesNames.TokEmb).Slice(Tokenizer.EndId * Config.DModel, Config.DModel).Fill(-50f);

      var result = Sampler().Generate(weights, "hi", new GenerationOptions(1.0f, 0, 1, 25));

      Assert.Equal(25, result.Ids.Count);
      Assert.Equal(FinishReason.Length, result.Finish);
   }

   [Fact]
   public void GenerationStopsAtTheEndOfStoryToken()
   {
      // Make the end token overwhelmingly likely: final LayerNorm bias of 1 and a large end embedding,
      // so logit(end) is about 50 x 16 and every other logit is small.
      var weights = RandomWeights();
      weights.Get(StoriesNames.LnFBias).Fill(1f);
      var embedding = weights.Get(StoriesNames.TokEmb);
      embedding.Slice(Tokenizer.EndId * Config.DModel, Config.DModel).Fill(50f);

      var result = Sampler().Generate(weights, "Once upon a time", new GenerationOptions(1.0f, 40, 3, 50));

      Assert.Equal(FinishReason.EndOfStory, result.Finish);
      Assert.Empty(result.Ids);
      Assert.Equal("", result.Text);
   }

   [Fact]
   public void TopKOfOneIsGreedyDecoding()
   {
      var weights = RandomWeights(8);
      var sampler = Sampler();
      var greedy = sampler.Generate(weights, "ab", new GenerationOptions(1.0f, 1, 123, 30));
      var otherSeed = sampler.Generate(weights, "ab", new GenerationOptions(1.0f, 1, 456, 30));
      Assert.Equal(greedy.Ids, otherSeed.Ids);   // the seed does not matter when only one choice is left

      // Reference: argmax of the last position's logits, lowest id on a tie, one token at a time.
      var model = new StoriesTransformer(new ManagedMatMul(1), 1);
      var ids = new List<int>(Tokenizer.Encode("ab"));
      var expected = new List<int>();
      for (var i = 0; i < 30; i++)
      {
         var window = ids.Skip(Math.Max(0, ids.Count - Config.Context)).ToArray();
         var logits = model.Forward(weights, window, 1, window.Length, new StoriesActivations(Config, 1, Config.Context), lastOnly: true).ToArray();
         var best = 0;
         for (var t = 1; t < logits.Length; t++)
            if (logits[t] > logits[best])
               best = t;
         if (best == Tokenizer.EndId)
            break;
         ids.Add(best);
         expected.Add(best);
      }

      Assert.Equal(expected, greedy.Ids);
   }

   [Fact]
   public void ALowTemperatureApproachesGreedyAndAHighOneSpreadsOut()
   {
      var weights = RandomWeights(2);
      var greedy = Sampler().Generate(weights, "ab", new GenerationOptions(1.0f, 1, 1, 30)).Ids;
      var cold = Sampler().Generate(weights, "ab", new GenerationOptions(0.01f, 0, 77, 30)).Ids;
      Assert.Equal(greedy, cold);

      var hotA = Sampler().Generate(weights, "ab", new GenerationOptions(5f, 0, 1, 30)).Ids;
      var hotB = Sampler().Generate(weights, "ab", new GenerationOptions(5f, 0, 2, 30)).Ids;
      Assert.NotEqual(hotA, hotB);
   }

   [Fact]
   public void TopKLimitsTheChoicesToTheBestTokens()
   {
      var weights = RandomWeights(6);
      var model = new StoriesTransformer(new ManagedMatMul(1), 1);
      var logits = model.Forward(weights, Tokenizer.Encode("ab"), 1, 2, new StoriesActivations(Config, 1, Config.Context), lastOnly: true).ToArray();
      var top3 = Enumerable.Range(0, logits.Length).OrderByDescending(i => logits[i]).ThenBy(i => i).Take(3).ToHashSet();

      // The first generated token over many seeds is always one of the three best.
      var firsts = Enumerable.Range(0, 60)
         .Select(seed => Sampler().Generate(weights, "ab", new GenerationOptions(2f, 3, seed, 1)).Ids.FirstOrDefault(-1))
         .ToList();

      Assert.All(firsts.Where(f => f >= 0), f => Assert.Contains(f, top3));
      Assert.True(firsts.Distinct().Count() > 1, "with temperature 2 more than one of the three is picked");
   }

   [Fact]
   public void InvalidOptionsAreRejectedWithTheFieldNamed()
   {
      var weights = RandomWeights();
      var zero = Assert.Throws<ArgumentException>(() => Sampler().Generate(weights, "x", new GenerationOptions(Temperature: 0)));
      Assert.Contains("temperature", zero.Message);
      Assert.Throws<ArgumentException>(() => Sampler().Generate(weights, "x", new GenerationOptions(Temperature: -1)));
      Assert.Throws<ArgumentException>(() => Sampler().Generate(weights, "x", new GenerationOptions(Temperature: float.NaN)));
      Assert.Contains("top-k", Assert.Throws<ArgumentException>(() => Sampler().Generate(weights, "x", new GenerationOptions(TopK: -1))).Message);
      Assert.Contains("max tokens", Assert.Throws<ArgumentException>(() => Sampler().Generate(weights, "x", new GenerationOptions(MaxTokens: 0))).Message);
   }

   [Fact]
   public void ASplitUtf8CharacterIsHeldUntilItIsComplete()
   {
      // Random weights over byte tokens produce many partial characters.
      var weights = RandomWeights(4);
      var sampler = Sampler();
      var tokens = sampler.Stream(weights, "go", new GenerationOptions(2f, 0, 12, 150)).ToList();

      Assert.Contains(tokens, t => t.Text.Length == 0 && t.Id >= 0);   // a byte that did not complete a character
      var streamed = string.Concat(tokens.Select(t => t.Text));
      var whole = Tokenizer.Decode(tokens.Where(t => t.Id >= 0).Select(t => t.Id).ToArray());
      Assert.Equal(whole, streamed);
   }

   [Fact]
   public void ALongPromptUsesTheLastWindowAndAnEmptyPromptWorks()
   {
      var weights = RandomWeights();
      var options = new GenerationOptions(1f, 10, 4, 12);

      var longPrompt = Sampler().Generate(weights, new string('a', 100), options);
      var again = Sampler().Generate(weights, new string('a', 100), options);
      Assert.Equal(longPrompt.Ids, again.Ids);

      var empty = Sampler().Generate(weights, "", options);
      Assert.NotNull(empty.Text);
      Assert.True(empty.Ids.Count <= 12);
   }

   [Fact]
   public void WeightsForAnotherVocabularyAreRefused()
   {
      var weights = StoriesTestSupport.RandomWeights(Config with { Vocab = 300 }, 1);
      Assert.Contains("vocabulary", Assert.Throws<ArgumentException>(() => Sampler().Generate(weights, "x", new GenerationOptions())).Message);
   }

   [Fact]
   public void CancellationStopsGeneration()
   {
      using var cancel = new CancellationTokenSource();
      cancel.Cancel();
      Assert.Throws<OperationCanceledException>(() => Sampler().Generate(RandomWeights(), "x", new GenerationOptions(), cancel.Token));
   }
}
