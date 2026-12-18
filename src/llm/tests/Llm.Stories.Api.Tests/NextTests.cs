using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using Llm.Stories.Api.Model;

namespace Llm.Stories.Api.Tests;

public class NextTests : IClassFixture<StoriesApiFactory>
{
   private readonly StoriesApiFactory _factory;
   private readonly HttpClient _client;

   public NextTests(StoriesApiFactory factory)
   {
      _factory = factory;
      _client = factory.CreateClient();
   }

   private static async Task<JsonElement> Next(HttpClient client, object request)
   {
      var response = await client.PostAsJsonAsync("/api/stories/next", request);
      Assert.Equal(HttpStatusCode.OK, response.StatusCode);
      return await response.Content.ReadFromJsonAsync<JsonElement>();
   }

   private Task<JsonElement> Next(object request) => Next(_client, request);

   private static JsonElement[] Candidates(JsonElement response) => response.GetProperty("candidates").EnumerateArray().ToArray();

   [Fact]
   public async Task TheResponseListsTheMostLikelyTokensInOrderAndTheRestOfTheProbability()
   {
      var result = await Next(new { text = "Once upon a time", temperature = 0.9, topK = 0, candidates = 12 });
      var candidates = Candidates(result);

      Assert.Equal(12, candidates.Length);
      for (var i = 1; i < candidates.Length; i++)
         Assert.True(candidates[i].GetProperty("probability").GetDouble() <= candidates[i - 1].GetProperty("probability").GetDouble());

      var listed = candidates.Sum(c => c.GetProperty("probability").GetDouble());
      Assert.Equal(1.0, listed + result.GetProperty("otherProbability").GetDouble(), 5);
      Assert.Equal(_factory.Tokenizer.Encode("Once upon a time").Length, result.GetProperty("promptTokens").GetInt32());
      Assert.Equal(0, result.GetProperty("contextStart").GetInt32());
      Assert.Equal(_factory.Tokenizer.VocabSize, result.GetProperty("keptCount").GetInt32());
      Assert.True(result.GetProperty("entropyBits").GetDouble() > 0);
      Assert.Equal("Once upon a time", result.GetProperty("textSoFar").GetString());
      Assert.All(candidates, c => Assert.Equal(_factory.Tokenizer.TokenText(c.GetProperty("tokenId").GetInt32()), c.GetProperty("display").GetString()));
      Assert.Equal(JsonValueKind.Null, result.GetProperty("drawn").ValueKind);
   }

   [Fact]
   public async Task TopKMarksTheExcludedTokensAndRenormalizesTheKeptOnes()
   {
      var result = await Next(new { text = "Once", temperature = 1.0, topK = 5, candidates = 30 });
      var candidates = Candidates(result);

      Assert.Equal(5, result.GetProperty("keptCount").GetInt32());
      Assert.Equal(Enumerable.Range(0, 30).Select(i => i < 5), candidates.Select(c => c.GetProperty("keptByTopK").GetBoolean()));
      Assert.Equal(1.0, candidates.Sum(c => c.GetProperty("sampledProbability").GetDouble()), 5);
      Assert.All(candidates.Skip(5), c => Assert.Equal(0, c.GetProperty("sampledProbability").GetDouble()));
      Assert.True(candidates[0].GetProperty("sampledProbability").GetDouble() > candidates[0].GetProperty("probability").GetDouble());
   }

   [Fact]
   public async Task TheSameRequestGivesTheSameResponse()
   {
      object request = new { text = "Once upon", temperature = 0.7, topK = 20, candidates = 8, pickedTokenIds = new[] { 65 }, draw = new { seed = 9 } };
      var first = await (await _client.PostAsJsonAsync("/api/stories/next", request)).Content.ReadAsStringAsync();
      var second = await (await _client.PostAsJsonAsync("/api/stories/next", request)).Content.ReadAsStringAsync();
      Assert.Equal(first, second);
   }

   [Fact]
   public async Task OmittedFieldsTakeTheDefaultsAndEmptyTextStartsAfterTheEndToken()
   {
      var result = await Next(new { });
      Assert.Equal(1, result.GetProperty("promptTokens").GetInt32());
      Assert.Equal(RequestLimits.DefaultNextCandidates, Candidates(result).Length);
      Assert.Equal(RequestLimits.DefaultTopK, result.GetProperty("keptCount").GetInt32());
      Assert.Equal("", result.GetProperty("textSoFar").GetString());
   }

   [Fact]
   public async Task ALongTextShowsWhereTheContextWindowStarts()
   {
      var text = string.Concat(Enumerable.Repeat("Once upon a time. ", 12));
      var result = await Next(new { text });
      var tokens = _factory.Tokenizer.Encode(text).Length;
      Assert.True(tokens > _factory.Weights.Config.Context);
      Assert.Equal(tokens - _factory.Weights.Config.Context, result.GetProperty("contextStart").GetInt32());
   }

   [Fact]
   public async Task ThePublishedLimitsAreTheValidatedOnes()
   {
      var model = await _client.GetFromJsonAsync<JsonElement>("/api/stories/model");
      var next = model.GetProperty("capabilities").GetProperty("next");
      Assert.Equal(RequestLimits.MaxNextCandidates, next.GetProperty("candidates").GetProperty("max").GetInt32());
      Assert.Equal(1, next.GetProperty("candidates").GetProperty("min").GetInt32());
      Assert.Equal(RequestLimits.MaxTextChars, next.GetProperty("maxTextChars").GetInt32());
   }

   [Fact]
   public async Task APickedTokenThatIsHalfACharacterIsAppendedOnlyWhenTheCharacterIsComplete()
   {
      // The fixture tokenizer never saw "é": its two UTF-8 bytes (C3, A9) are separate tokens.
      var first = await Next(new { text = "caf", pickedTokenIds = new[] { 0xC3 } });
      Assert.Equal("caf", first.GetProperty("textSoFar").GetString());
      Assert.Equal(1, first.GetProperty("pendingBytes").GetInt32());
      Assert.Equal(_factory.Tokenizer.Encode("caf").Length + 1, first.GetProperty("promptTokens").GetInt32());

      var second = await Next(new { text = "caf", pickedTokenIds = new[] { 0xC3, 0xA9 } });
      Assert.Equal("café", second.GetProperty("textSoFar").GetString());
      Assert.Equal(0, second.GetProperty("pendingBytes").GetInt32());
   }

   [Fact]
   public async Task TheDrawIsTheFirstTokenOfAGenerationWithTheSameStateAndSeed()
   {
      foreach (var seed in new[] { 3, 7, 11 })
      {
         var next = await Next(new { text = "Once upon a time", temperature = 0.9, topK = 5, candidates = 10, draw = new { seed } });

         var response = await _client.PostAsJsonAsync("/api/stories/generate", new { prompt = "Once upon a time", temperature = 0.9, topK = 5, seed, maxTokens = 1, candidates = 10 });
         var records = (await response.Content.ReadAsStringAsync()).Split('\n', StringSplitOptions.RemoveEmptyEntries).Select(l => JsonDocument.Parse(l).RootElement.Clone()).ToArray();
         var step = records.First(r => r.GetProperty("type").GetString() == "step");

         var drawn = next.GetProperty("drawn");
         Assert.Equal(step.GetProperty("tokenId").GetInt32(), drawn.GetProperty("tokenId").GetInt32());
         Assert.Equal(step.GetProperty("probability").GetDouble(), drawn.GetProperty("probability").GetDouble(), 9);
         Assert.Equal(step.GetProperty("sampledProbability").GetDouble(), drawn.GetProperty("sampledProbability").GetDouble(), 9);
         Assert.Equal(step.GetProperty("text").GetString(), next.GetProperty("textSoFar").GetString()!["Once upon a time".Length..]);

         // The candidates are the ones the generate stream reports for that step.
         var fromStream = step.GetProperty("candidates").EnumerateArray().Select(c => (c.GetProperty("tokenId").GetInt32(), c.GetProperty("probability").GetDouble())).ToArray();
         var fromNext = Candidates(next).Select(c => (c.GetProperty("tokenId").GetInt32(), c.GetProperty("probability").GetDouble())).ToArray();
         Assert.Equal(fromStream.Select(c => c.Item1), fromNext.Select(c => c.Item1));
         Assert.Equal(fromStream.Select(c => c.Item2), fromNext.Select(c => c.Item2).ToArray(), new TolerantComparer());
      }
   }

   private sealed class TolerantComparer : IEqualityComparer<double>
   {
      public bool Equals(double x, double y) => Math.Abs(x - y) < 1e-9;

      public int GetHashCode(double obj) => 0;
   }

   [Fact]
   public async Task EveryInvalidFieldIsNamed()
   {
      var response = await _client.PostAsJsonAsync("/api/stories/next", new
      {
         text = new string('a', RequestLimits.MaxTextChars + 1),
         temperature = 0,
         topK = -1,
         candidates = RequestLimits.MaxNextCandidates + 1,
         pickedTokenIds = new[] { -4 },
         draw = new { seed = -1 },
      });
      Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
      var errors = (await response.Content.ReadFromJsonAsync<JsonElement>()).GetProperty("errors");
      foreach (var field in new[] { "text", "temperature", "topK", "candidates", "pickedTokenIds", "seed" })
         Assert.True(errors.TryGetProperty(field, out _), field);
   }

   [Fact]
   public async Task TooManyPickedTokensAreRefused()
   {
      var response = await _client.PostAsJsonAsync("/api/stories/next", new { pickedTokenIds = Enumerable.Repeat(65, _factory.Weights.Config.Context + 1).ToArray() });
      Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
      Assert.True((await response.Content.ReadFromJsonAsync<JsonElement>()).GetProperty("errors").TryGetProperty("pickedTokenIds", out _));
   }

   [Fact]
   public async Task DecodeGivesTheTextOfATokenSequenceAndHoldsBackHalfACharacter()
   {
      var ids = _factory.Tokenizer.Encode("Once upon a time");
      var whole = await (await _client.PostAsJsonAsync("/api/stories/decode", new { tokenIds = ids })).Content.ReadFromJsonAsync<JsonElement>();
      Assert.Equal("Once upon a time", whole.GetProperty("text").GetString());
      Assert.Equal(0, whole.GetProperty("pendingBytes").GetInt32());

      var half = await (await _client.PostAsJsonAsync("/api/stories/decode", new { tokenIds = new[] { 99, 0xC3 } })).Content.ReadFromJsonAsync<JsonElement>();
      Assert.Equal("c", half.GetProperty("text").GetString());
      Assert.Equal(1, half.GetProperty("pendingBytes").GetInt32());
   }

   [Fact]
   public async Task DecodeRefusesBadIdsAndTooManyTokens()
   {
      var bad = await _client.PostAsJsonAsync("/api/stories/decode", new { tokenIds = new[] { -1 } });
      Assert.Equal(HttpStatusCode.BadRequest, bad.StatusCode);
      var tooMany = await _client.PostAsJsonAsync("/api/stories/decode", new { tokenIds = Enumerable.Repeat(65, _factory.Weights.Config.Context + 1).ToArray() });
      Assert.True((await tooMany.Content.ReadFromJsonAsync<JsonElement>()).GetProperty("errors").TryGetProperty("tokenIds", out _));
   }

   [Fact]
   public async Task WithoutAModelTheAnswerIs503()
   {
      using var factory = new StoriesApiFactory(Fixture.OnlyTokenizer);
      var response = await factory.CreateClient().PostAsJsonAsync("/api/stories/next", new { text = "x" });
      Assert.Equal(HttpStatusCode.ServiceUnavailable, response.StatusCode);
   }
}
