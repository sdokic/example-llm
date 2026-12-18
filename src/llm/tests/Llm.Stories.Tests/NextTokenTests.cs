using Llm.Stories.Core.Linear;
using Llm.Stories.Core.Model;
using Llm.Stories.Core.Sampling;
using Llm.Stories.Core.Tokenization;

namespace Llm.Stories.Tests;

/// <summary>The next-token distribution of case 029: the numbers on screen are the ones the sampler draws from.</summary>
public class NextTokenTests
{
   private static readonly StoriesConfig Config = new(Blocks: 1, DModel: 16, Heads: 2, FeedForward: 32, Context: 8, Vocab: 257);
   private static readonly BpeTokenizer Tokenizer = new([]);

   private static StoriesSampler Sampler() => new(new StoriesTransformer(new ManagedMatMul(1), 1), Tokenizer);

   private static StoriesWeights Weights() => StoriesTestSupport.RandomWeights(Config, 21, std: 0.5);

   private static float[] RandomLogits(int vocab, int seed)
   {
      var random = new Random(seed);
      return Enumerable.Range(0, vocab).Select(_ => (float)(random.NextDouble() * 6 - 3)).ToArray();
   }

   [Theory]
   [InlineData(0.8f, 0)]
   [InlineData(1.0f, 40)]
   [InlineData(2.0f, 5)]
   public void VocabularyProbabilitiesSumToOneAndTopKRenormalizes(float temperature, int topK)
   {
      var logits = RandomLogits(300, 1);
      var all = NextTokenDistribution.Describe(logits, temperature, topK, 300);

      Assert.Equal(1.0, all.Candidates.Sum(c => c.Probability), 1e-9);
      Assert.Equal(0, all.OtherProbability, 1e-9);
      Assert.Equal(topK == 0 ? 300 : topK, all.KeptCount);
      Assert.Equal(all.KeptCount, all.Candidates.Count(c => c.KeptByTopK));
      Assert.Equal(1.0, all.Candidates.Sum(c => c.SampledProbability), 1e-9);
      Assert.All(all.Candidates.Where(c => !c.KeptByTopK), c => Assert.Equal(0, c.SampledProbability));

      var few = NextTokenDistribution.Describe(logits, temperature, topK, 5);
      Assert.Equal(5, few.Candidates.Count);
      Assert.Equal(1.0, few.Candidates.Sum(c => c.Probability) + few.OtherProbability, 1e-9);
      for (var i = 1; i < 5; i++)
         Assert.True(few.Candidates[i].Probability <= few.Candidates[i - 1].Probability);
   }

   [Fact]
   public void EntropyOfAUniformDistributionIsLogTwoOfTheVocabulary()
   {
      var uniform = NextTokenDistribution.Describe(new float[4096], 0.8f, 0, 3);
      Assert.Equal(12.0, uniform.EntropyBits, 1e-9);
      Assert.Equal(4096, uniform.KeptCount);

      var halved = NextTokenDistribution.Describe(new float[4096], 0.8f, 1024, 3);
      Assert.Equal(10.0, halved.EntropyBits, 1e-9);
   }

   [Fact]
   public void EntropyOfASingleKeptTokenIsZeroAndTopOneKeepsTheLowestIdOnTies()
   {
      var logits = RandomLogits(50, 3);
      logits[7] = logits[3] = 100f; // a tie for the maximum
      var one = NextTokenDistribution.Describe(logits, 1f, 1, 3);

      Assert.Equal(0, one.EntropyBits, 1e-12);
      Assert.Equal(1, one.KeptCount);
      Assert.Equal([3, 7], one.Candidates.Take(2).Select(c => c.TokenId));
      Assert.True(one.Candidates[0].KeptByTopK);
      Assert.False(one.Candidates[1].KeptByTopK);
      Assert.Equal(1.0, one.Candidates[0].SampledProbability, 1e-12);
   }

   [Fact]
   public void ALowerTemperatureSharpensAndAHigherOneFlattens()
   {
      var logits = RandomLogits(300, 5);
      var cold = NextTokenDistribution.Describe(logits, 0.3f, 0, 1);
      var warm = NextTokenDistribution.Describe(logits, 1.0f, 0, 1);
      var hot = NextTokenDistribution.Describe(logits, 2.0f, 0, 1);

      Assert.True(cold.Candidates[0].Probability > warm.Candidates[0].Probability);
      Assert.True(warm.Candidates[0].Probability > hot.Candidates[0].Probability);
      Assert.True(cold.EntropyBits < warm.EntropyBits && warm.EntropyBits < hot.EntropyBits);
   }

   [Fact]
   public void ADescriptionAndTheSamplerAgreeOnTheCandidates()
   {
      var weights = Weights();
      var sampler = Sampler();
      var options = new GenerationOptions(0.9f, 4, 11, 1, Candidates: 6);
      var step = sampler.Stream(weights, "once", options).First(t => t.Id >= 0);

      var logits = sampler.NextLogits(weights, sampler.EncodePrompt("once"), out var start);
      var described = NextTokenDistribution.Describe(logits, 0.9f, 4, 6);

      Assert.Equal(step.ContextStart, start);
      Assert.Equal(step.Candidates!.Select(c => c.TokenId), described.Candidates.Select(c => c.TokenId));
      Assert.Equal(step.Candidates!.Select(c => c.Probability), described.Candidates.Select(c => c.Probability));
      Assert.Equal(step.Candidates!.Select(c => c.KeptByTopK), described.Candidates.Select(c => c.KeptByTopK));
   }

   [Theory]
   [InlineData(0)]
   [InlineData(5)]
   [InlineData(40)]
   public void TheDrawForASeedIsTheFirstTokenOfAGenerationWithThatSeed(int topK)
   {
      var weights = Weights();
      var sampler = Sampler();
      var logits = sampler.NextLogits(weights, sampler.EncodePrompt("once"), out _);
      var checkedAny = false;

      for (var seed = 0; seed < 25; seed++)
      {
         var first = sampler.Stream(weights, "once", new GenerationOptions(0.9f, topK, seed, 1)).FirstOrDefault(t => t.Id >= 0);
         var drawn = StoriesSampler.DrawFirst(logits, 0.9f, topK, seed);
         if (first is null)
         {
            Assert.Equal(Tokenizer.EndId, drawn.TokenId);
            continue;
         }

         checkedAny = true;
         Assert.Equal(first.Id, drawn.TokenId);
         Assert.Equal(first.Probability, drawn.SampledProbability, 1e-12);
         Assert.Equal(first.VocabProbability, drawn.Probability, 1e-9);
      }

      Assert.True(checkedAny);
   }

   [Fact]
   public void ALongTextIsCutToTheContextWindow()
   {
      var weights = Weights();
      var sampler = Sampler();
      var ids = Enumerable.Range(65, 20).ToArray();
      sampler.NextLogits(weights, ids, out var start);
      Assert.Equal(20 - Config.Context, start);
   }
}
