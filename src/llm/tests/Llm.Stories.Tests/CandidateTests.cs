using Llm.Stories.Core.Linear;
using Llm.Stories.Core.Model;
using Llm.Stories.Core.Sampling;
using Llm.Stories.Core.Tokenization;

namespace Llm.Stories.Tests;

/// <summary>The per-step candidate report added for the stories API (case 026): it describes the
/// distribution and never changes which token is drawn.</summary>
public class CandidateTests
{
   private static readonly StoriesConfig Config = new(Blocks: 1, DModel: 16, Heads: 2, FeedForward: 32, Context: 8, Vocab: 257);

   private static readonly BpeTokenizer Tokenizer = new([]);

   private static StoriesSampler Sampler() => new(new StoriesTransformer(new ManagedMatMul(1), 1), Tokenizer);

   private static StoriesWeights Weights() => StoriesTestSupport.RandomWeights(Config, 21, std: 0.5);

   [Theory]
   [InlineData(0)]
   [InlineData(40)]
   [InlineData(1)]
   public void ReportingCandidatesDoesNotChangeTheTokensThatAreDrawn(int topK)
   {
      var weights = Weights();
      var plain = Sampler().Generate(weights, "once", new GenerationOptions(0.9f, topK, 17, 40));
      var withCandidates = Sampler().Generate(weights, "once", new GenerationOptions(0.9f, topK, 17, 40, Candidates: 12));

      Assert.Equal(plain.Ids, withCandidates.Ids);
      Assert.Equal(plain.Text, withCandidates.Text);
   }

   [Fact]
   public void CandidatesAreSortedByProbabilityAndMarkTheTopKBoundary()
   {
      var tokens = Sampler().Stream(Weights(), "once", new GenerationOptions(1.0f, 4, 5, 10, Candidates: 10)).Where(t => t.Id >= 0).ToList();

      Assert.NotEmpty(tokens);
      foreach (var token in tokens)
      {
         var candidates = token.Candidates!;
         Assert.Equal(10, candidates.Count);
         for (var i = 1; i < candidates.Count; i++)
            Assert.True(candidates[i].Probability <= candidates[i - 1].Probability);

         Assert.Equal(candidates.Select((c, i) => i < 4).ToArray(), candidates.Select(c => c.KeptByTopK).ToArray());
         Assert.True(candidates.Sum(c => c.Probability) <= 1.0 + 1e-9);
         Assert.All(candidates, c => Assert.InRange(c.Probability, 0, 1));
      }
   }

   [Fact]
   public void TheChosenTokenHasTheSameVocabularyProbabilityAsItsCandidateEntry()
   {
      var tokens = Sampler().Stream(Weights(), "once", new GenerationOptions(0.8f, 0, 3, 30, Candidates: 257)).Where(t => t.Id >= 0).ToList();

      foreach (var token in tokens)
      {
         var entry = token.Candidates!.Single(c => c.TokenId == token.Id);
         Assert.Equal(entry.Probability, token.VocabProbability, 12);
         Assert.True(token.Probability >= token.VocabProbability - 1e-6, "after top-k the probability is renormalized, so it is never smaller");
      }
   }

   [Fact]
   public void WithNoLimitTheDrawProbabilityIsTheVocabularyProbability()
   {
      var tokens = Sampler().Stream(Weights(), "once", new GenerationOptions(1.0f, 0, 3, 10, Candidates: 3)).Where(t => t.Id >= 0).ToList();
      Assert.All(tokens, t => Assert.Equal(t.VocabProbability, t.Probability, 5));
   }

   [Fact]
   public void ZeroCandidatesReportsNoneButStillTheVocabularyProbability()
   {
      var token = Sampler().Stream(Weights(), "once", new GenerationOptions(1.0f, 0, 3, 5)).First(t => t.Id >= 0);
      Assert.Null(token.Candidates);
      Assert.InRange(token.VocabProbability, 0, 1);
      Assert.True(token.VocabProbability > 0);
   }

   [Fact]
   public void TheContextStartMovesOnceThePromptAndStoryOutgrowTheWindow()
   {
      var tokens = Sampler().Stream(Weights(), "abcd", new GenerationOptions(1.0f, 10, 8, 12)).Where(t => t.Id >= 0).ToList();

      // Window of 8: with a 4-token prompt the window starts at 0 until the story has 8 tokens, then slides by one.
      for (var i = 0; i < tokens.Count; i++)
         Assert.Equal(Math.Max(0, 4 + i - Config.Context), tokens[i].ContextStart);
   }

   [Fact]
   public void AnEmptyPromptStartsFromTheEndToken()
   {
      Assert.Equal([Tokenizer.EndId], Sampler().EncodePrompt(""));
      Assert.Equal(Tokenizer.Encode("hi"), Sampler().EncodePrompt("hi"));
   }

   [Fact]
   public void NegativeCandidatesAreRejected()
   {
      Assert.Contains("candidates", Assert.Throws<ArgumentException>(() => Sampler().Generate(Weights(), "x", new GenerationOptions(Candidates: -1))).Message);
   }
}
