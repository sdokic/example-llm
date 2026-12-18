using System.Net;
using System.Net.Http.Json;
using System.Text;
using System.Text.Json;
using Llm.Stories.Api.Model;
using Llm.Stories.Core.Model;
using Llm.Stories.Core.Tokenization;

namespace Llm.Stories.Api.Tests;

public class ModelAndTokenizerTests : IClassFixture<StoriesApiFactory>
{
   private readonly StoriesApiFactory _factory;
   private readonly HttpClient _client;

   public ModelAndTokenizerTests(StoriesApiFactory factory)
   {
      _factory = factory;
      _client = factory.CreateClient();
   }

   // ---- model ----

   [Fact]
   public async Task TheModelDescriptionHasTheConfigTensorsAndTotalComputedFromTheSpec()
   {
      var model = await _client.GetFromJsonAsync<JsonElement>("/api/stories/model");
      var spec = new StoriesSpec(_factory.Weights.Config);

      var config = model.GetProperty("config");
      Assert.Equal(1, config.GetProperty("blocks").GetInt32());
      Assert.Equal(16, config.GetProperty("dModel").GetInt32());
      Assert.Equal(2, config.GetProperty("heads").GetInt32());
      Assert.Equal(8, config.GetProperty("headSize").GetInt32());
      Assert.Equal(32, config.GetProperty("feedForward").GetInt32());
      Assert.Equal(16, config.GetProperty("context").GetInt32());
      Assert.Equal(_factory.Tokenizer.VocabSize, config.GetProperty("vocab").GetInt32());

      var tensors = model.GetProperty("parameters").GetProperty("tensors").EnumerateArray().ToArray();
      Assert.Equal(spec.Tensors.Select(t => t.Name), tensors.Select(t => t.GetProperty("name").GetString()));
      Assert.Equal(spec.Tensors.Select(t => t.Count), tensors.Select(t => t.GetProperty("count").GetInt32()));
      Assert.Equal(spec.Tensors[0].Shape, tensors[0].GetProperty("shape").EnumerateArray().Select(e => e.GetInt32()));
      Assert.Equal(spec.Total, model.GetProperty("parameters").GetProperty("total").GetInt32());
      Assert.Equal(tensors.Sum(t => t.GetProperty("count").GetInt32()), spec.Total);
   }

   [Fact]
   public async Task TheTokenizerSummaryAndCapabilitiesAreReported()
   {
      var model = await _client.GetFromJsonAsync<JsonElement>("/api/stories/model");

      var tokenizer = model.GetProperty("tokenizer");
      Assert.Equal(_factory.Tokenizer.VocabSize, tokenizer.GetProperty("vocabSize").GetInt32());
      Assert.Equal(256, tokenizer.GetProperty("endId").GetInt32());
      Assert.Equal(_factory.Tokenizer.Identity, tokenizer.GetProperty("identity").GetString());

      var generation = model.GetProperty("capabilities").GetProperty("generation");
      Assert.Equal(RequestLimits.MaxTemperature, generation.GetProperty("temperature").GetProperty("max").GetSingle());
      Assert.True(generation.GetProperty("temperature").GetProperty("minExclusive").GetBoolean());
      Assert.Equal(RequestLimits.DefaultTemperature, generation.GetProperty("temperature").GetProperty("default").GetSingle());
      Assert.Equal(_factory.Tokenizer.VocabSize, generation.GetProperty("topK").GetProperty("max").GetInt32());
      Assert.Equal(RequestLimits.MaxMaxTokens, generation.GetProperty("maxTokens").GetProperty("max").GetInt32());
      Assert.Equal(RequestLimits.DefaultSeed, generation.GetProperty("seed").GetProperty("default").GetInt64());
      Assert.Equal(RequestLimits.MaxCandidates, generation.GetProperty("candidates").GetProperty("max").GetInt32());
      Assert.Equal(RequestLimits.MaxTextChars, generation.GetProperty("maxPromptChars").GetInt32());
      Assert.Equal(RequestLimits.MaxTextChars, model.GetProperty("capabilities").GetProperty("tokenize").GetProperty("maxTextChars").GetInt32());
      Assert.Equal(RequestLimits.MaxPageSize, model.GetProperty("capabilities").GetProperty("vocabulary").GetProperty("pageSize").GetProperty("max").GetInt32());
   }

   [Fact]
   public async Task TheNoticesStateTheLimitsAndTheLicense()
   {
      var model = await _client.GetFromJsonAsync<JsonElement>("/api/stories/model");
      var notices = model.GetProperty("notices").EnumerateArray().Select(n => n.GetString()!).ToArray();

      Assert.Contains(notices, n => n.Contains("not a chatbot", StringComparison.Ordinal));
      Assert.Contains(notices, n => n.Contains("drift off topic", StringComparison.Ordinal));
      Assert.Contains(notices, n => n.Contains("cdla-sharing-1.0", StringComparison.Ordinal));
      Assert.Contains(notices, n => n.Contains(new StoriesSpec(_factory.Weights.Config).Total.ToString("N0", System.Globalization.CultureInfo.CurrentCulture), StringComparison.Ordinal));
   }

   // ---- tokenize ----

   private async Task<JsonElement> Tokenize(string? text)
   {
      var response = await _client.PostAsJsonAsync("/api/stories/tokenize", new { text });
      Assert.Equal(HttpStatusCode.OK, response.StatusCode);
      return await response.Content.ReadFromJsonAsync<JsonElement>();
   }

   [Fact]
   public async Task TokenizeReturnsIdsDisplayTextAndCounts()
   {
      const string text = "Once upon a time, a little dog";
      var result = await Tokenize(text);

      var expectedIds = _factory.Tokenizer.Encode(text);
      var tokens = result.GetProperty("tokens").EnumerateArray().ToArray();
      Assert.Equal(expectedIds, tokens.Select(t => t.GetProperty("id").GetInt32()));
      Assert.Equal(expectedIds.Select(_factory.Tokenizer.TokenText), tokens.Select(t => t.GetProperty("display").GetString()));
      Assert.Equal(expectedIds.Select(_factory.Tokenizer.ByteLength), tokens.Select(t => t.GetProperty("byteLength").GetInt32()));
      Assert.All(tokens, t => Assert.False(t.GetProperty("isEnd").GetBoolean()));

      Assert.Equal(text.Length, result.GetProperty("characters").GetInt32());
      Assert.Equal(expectedIds.Length, result.GetProperty("tokenCount").GetInt32());
      Assert.Equal((double)text.Length / expectedIds.Length, result.GetProperty("charactersPerToken").GetDouble(), 9);
      Assert.Equal(text, result.GetProperty("decoded").GetString());
      Assert.True(expectedIds.Length < text.Length, "the fixture tokenizer has learned merges");
   }

   [Theory]
   [InlineData("Plain ASCII, with punctuation! And digits 123.")]
   [InlineData("café naïve — “quotes”")]
   [InlineData("emoji 😀🙂 and 日本語")]
   [InlineData("line one\nline two\n\n\ttabbed")]
   public async Task DecodedTextEqualsTheInputForAnyUtf8(string text)
   {
      var result = await Tokenize(text);
      Assert.Equal(text, result.GetProperty("decoded").GetString());
   }

   [Fact]
   public async Task SplitCharactersShowTheirBytesAndNewlinesAreEscaped()
   {
      var result = await Tokenize("é\n");
      var displays = result.GetProperty("tokens").EnumerateArray().Select(t => t.GetProperty("display").GetString()).ToArray();

      // The fixture tokenizer never saw "é": its two UTF-8 bytes are separate tokens that cannot be shown as text.
      Assert.Contains("\\xC3", displays);
      Assert.Contains("\\xA9", displays);
      Assert.Contains("\\n", displays);
   }

   [Fact]
   public async Task TheEndMarkerIsOneSpecialToken()
   {
      var result = await Tokenize("a<|endoftext|>b");
      var tokens = result.GetProperty("tokens").EnumerateArray().ToArray();

      Assert.Equal(3, tokens.Length);
      Assert.True(tokens[1].GetProperty("isEnd").GetBoolean());
      Assert.Equal(256, tokens[1].GetProperty("id").GetInt32());
      Assert.False(tokens[0].GetProperty("isEnd").GetBoolean());
      Assert.Equal("a<|endoftext|>b", result.GetProperty("decoded").GetString());
   }

   [Fact]
   public async Task EmptyAndMissingTextGiveZeroTokens()
   {
      foreach (var text in new string?[] { "", null })
      {
         var result = await Tokenize(text);
         Assert.Empty(result.GetProperty("tokens").EnumerateArray());
         Assert.Equal(0, result.GetProperty("tokenCount").GetInt32());
         Assert.Equal(0, result.GetProperty("charactersPerToken").GetDouble());
         Assert.Equal("", result.GetProperty("decoded").GetString());
      }
   }

   [Fact]
   public async Task TextAtTheLimitIsAcceptedAndLongerTextIsRefusedNamingTheField()
   {
      Assert.Equal(HttpStatusCode.OK, (await _client.PostAsJsonAsync("/api/stories/tokenize", new { text = new string('a', RequestLimits.MaxTextChars) })).StatusCode);

      var response = await _client.PostAsJsonAsync("/api/stories/tokenize", new { text = new string('a', RequestLimits.MaxTextChars + 1) });
      Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
      var problem = await response.Content.ReadFromJsonAsync<JsonElement>();
      Assert.True(problem.GetProperty("errors").TryGetProperty("text", out _));
   }

   [Fact]
   public async Task PieceIndexFollowsThePieceSplitterAndBytesJoinToTheInput()
   {
      const string text = "Once upon a time,\n\nthe dog ran.";
      var result = await Tokenize(text);
      var tokens = result.GetProperty("tokens").EnumerateArray().ToArray();

      var expected = _factory.Tokenizer.EncodePieces(text).SelectMany((piece, index) => piece.Select(_ => index)).ToArray();
      Assert.Equal(expected, tokens.Select(t => t.GetProperty("pieceIndex").GetInt32()));
      Assert.Equal(PieceSplitter.Split(text).Count, expected.Max() + 1);
      Assert.Equal(expected.OrderBy(i => i), expected); // never goes back

      var bytes = tokens.SelectMany(t => t.GetProperty("bytes").EnumerateArray().Select(b => (byte)b.GetInt32())).ToArray();
      Assert.Equal(Encoding.UTF8.GetBytes(text), bytes);
   }

   [Fact]
   public async Task ASplitEmojiGivesPartialTokensWhoseBytesJoinToTheCharacter()
   {
      var result = await Tokenize("😀");
      var tokens = result.GetProperty("tokens").EnumerateArray().ToArray();
      Assert.True(tokens.Length > 1, "the fixture tokenizer never saw an emoji");
      Assert.All(tokens, t => Assert.StartsWith("\\x", t.GetProperty("display").GetString(), StringComparison.Ordinal));
      var bytes = tokens.SelectMany(t => t.GetProperty("bytes").EnumerateArray().Select(b => (byte)b.GetInt32())).ToArray();
      Assert.Equal("😀", Encoding.UTF8.GetString(bytes));
   }

   [Fact]
   public async Task TheEndMarkerIsItsOwnPieceWithKindEnd()
   {
      var tokens = (await Tokenize("a<|endoftext|>b")).GetProperty("tokens").EnumerateArray().ToArray();
      Assert.Equal([0, 1, 2], tokens.Select(t => t.GetProperty("pieceIndex").GetInt32()));
      Assert.Equal("end", tokens[1].GetProperty("kind").GetString());
   }

   // ---- vocabulary ----

   private async Task<JsonElement> Vocabulary(string query)
   {
      var response = await _client.GetAsync("/api/stories/vocabulary" + query);
      Assert.Equal(HttpStatusCode.OK, response.StatusCode);
      return await response.Content.ReadFromJsonAsync<JsonElement>();
   }

   [Fact]
   public async Task TheVocabularyIsPagedInIdOrder()
   {
      var first = await Vocabulary("");
      var size = _factory.Tokenizer.VocabSize;

      Assert.Equal(size, first.GetProperty("total").GetInt32());
      Assert.Equal(0, first.GetProperty("offset").GetInt32());
      Assert.Equal(RequestLimits.DefaultPageSize, first.GetProperty("limit").GetInt32());
      var items = first.GetProperty("items").EnumerateArray().ToArray();
      Assert.Equal(RequestLimits.DefaultPageSize, items.Length);
      Assert.Equal(Enumerable.Range(0, RequestLimits.DefaultPageSize), items.Select(i => i.GetProperty("id").GetInt32()));

      var last = await Vocabulary($"?offset={size - 5}&limit=50");
      Assert.Equal(5, last.GetProperty("items").GetArrayLength());
      Assert.Equal(size - 1, last.GetProperty("items")[4].GetProperty("id").GetInt32());

      Assert.Equal(0, (await Vocabulary($"?offset={size + 10}")).GetProperty("items").GetArrayLength());
   }

   [Fact]
   public async Task LearnedTokensCarryTheTwoIdsTheyWereMergedFrom()
   {
      var page = await Vocabulary("?offset=255&limit=4");
      var items = page.GetProperty("items").EnumerateArray().ToArray();

      var byteToken = items[0]; // id 255
      Assert.Equal(JsonValueKind.Null, byteToken.GetProperty("left").ValueKind);
      Assert.Equal(1, byteToken.GetProperty("byteLength").GetInt32());

      var end = items[1]; // id 256
      Assert.True(end.GetProperty("isEnd").GetBoolean());
      Assert.Equal("<|endoftext|>", end.GetProperty("display").GetString());
      Assert.Equal(JsonValueKind.Null, end.GetProperty("left").ValueKind);

      var merge = items[2]; // id 257, the first learned merge
      var (left, right) = _factory.Tokenizer.Merges[0];
      Assert.Equal(257, merge.GetProperty("id").GetInt32());
      Assert.Equal(left, merge.GetProperty("left").GetInt32());
      Assert.Equal(right, merge.GetProperty("right").GetInt32());
      Assert.Equal(2, merge.GetProperty("byteLength").GetInt32());
      Assert.Equal(_factory.Tokenizer.Decode([257]), merge.GetProperty("display").GetString());
   }

   [Fact]
   public async Task VocabularyRowsCarryBytesAndKind()
   {
      var items = (await Vocabulary("?offset=65&limit=1")).GetProperty("items").EnumerateArray().Concat(
         (await Vocabulary("?offset=256&limit=2")).GetProperty("items").EnumerateArray()).ToArray();

      Assert.Equal("byte", items[0].GetProperty("kind").GetString());
      Assert.Equal([65], items[0].GetProperty("bytes").EnumerateArray().Select(b => b.GetInt32()));
      Assert.Equal("end", items[1].GetProperty("kind").GetString());
      Assert.Equal(Encoding.UTF8.GetBytes("<|endoftext|>").Select(b => (int)b), items[1].GetProperty("bytes").EnumerateArray().Select(b => b.GetInt32()));
      Assert.Equal("merge", items[2].GetProperty("kind").GetString());
      Assert.Equal(_factory.Tokenizer.GetTokenBytes(257).Select(b => (int)b), items[2].GetProperty("bytes").EnumerateArray().Select(b => b.GetInt32()));
   }

   [Fact]
   public async Task TheTwoPartsOfAMergeDecodeToTheTokenText()
   {
      var id = _factory.Tokenizer.VocabSize - 1;
      var item = (await Vocabulary($"?query={id}")).GetProperty("items").EnumerateArray().First(i => i.GetProperty("id").GetInt32() == id);
      var left = item.GetProperty("left").GetInt32();
      var right = item.GetProperty("right").GetInt32();
      Assert.Equal(_factory.Tokenizer.Decode([id]), _factory.Tokenizer.Decode([left]) + _factory.Tokenizer.Decode([right]));
   }

   [Fact]
   public async Task QueryFindsTokensByTextOrById()
   {
      var byText = await Vocabulary("?query=the&limit=200");
      var shown = byText.GetProperty("items").EnumerateArray().Select(i => i.GetProperty("display").GetString()!).ToArray();
      Assert.NotEmpty(shown);
      Assert.All(shown, d => Assert.Contains("the", d, StringComparison.Ordinal));
      Assert.Equal(byText.GetProperty("total").GetInt32(), Enumerable.Range(0, _factory.Tokenizer.VocabSize).Count(id => _factory.Tokenizer.TokenText(id).Contains("the", StringComparison.Ordinal)));

      var upper = await Vocabulary("?query=THE");
      Assert.Equal(0, upper.GetProperty("total").GetInt32()); // case sensitive

      var byId = await Vocabulary("?query=300");
      Assert.Contains(byId.GetProperty("items").EnumerateArray(), i => i.GetProperty("id").GetInt32() == 300);

      Assert.Equal(0, (await Vocabulary("?query=999999")).GetProperty("total").GetInt32());
   }

   [Theory]
   [InlineData("?offset=-1", "offset")]
   [InlineData("?limit=0", "limit")]
   [InlineData("?limit=201", "limit")]
   public async Task BadPagingIsRefusedNamingTheField(string query, string field)
   {
      var response = await _client.GetAsync("/api/stories/vocabulary" + query);
      Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
      Assert.True((await response.Content.ReadFromJsonAsync<JsonElement>()).GetProperty("errors").TryGetProperty(field, out _));
   }

   [Fact]
   public async Task EveryBadPagingFieldIsReportedTogether()
   {
      var response = await _client.GetAsync("/api/stories/vocabulary?offset=-1&limit=999&query=" + new string('x', RequestLimits.MaxQueryChars + 1));
      var errors = (await response.Content.ReadFromJsonAsync<JsonElement>()).GetProperty("errors");

      Assert.True(errors.TryGetProperty("offset", out _));
      Assert.True(errors.TryGetProperty("limit", out _));
      Assert.True(errors.TryGetProperty("query", out _));
   }
}
