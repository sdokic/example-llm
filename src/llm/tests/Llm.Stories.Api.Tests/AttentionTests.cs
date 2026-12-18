using System.Diagnostics;
using System.Net;
using System.Net.Http.Json;
using System.Text;
using System.Text.Json;
using Llm.Stories.Api.Endpoints;
using Llm.Stories.Core.Analysis;
using Llm.Stories.Core.Linear;
using Llm.Stories.Core.Model;

namespace Llm.Stories.Api.Tests;

public class AttentionTests : IClassFixture<StoriesApiFactory>
{
   private const string Text = "Once upon a time, a little dog named Max ran.";

   private readonly StoriesApiFactory _factory;
   private readonly HttpClient _client;

   public AttentionTests(StoriesApiFactory factory)
   {
      _factory = factory;
      _client = factory.CreateClient();
   }

   private async Task<JsonElement> Attention(object request)
   {
      var response = await _client.PostAsJsonAsync("/api/stories/attention", request);
      Assert.Equal(HttpStatusCode.OK, response.StatusCode);
      return await response.Content.ReadFromJsonAsync<JsonElement>();
   }

   private static double[][] Matrix(JsonElement head) =>
      head.GetProperty("weights").EnumerateArray().Select(r => r.EnumerateArray().Select(v => v.GetDouble()).ToArray()).ToArray();

   /// <summary>The attention a direct forward pass in Core captures for the same text.</summary>
   private (StoriesActivations Activations, int Tokens) Direct(string text)
   {
      var ids = _factory.Tokenizer.Encode(text);
      var activations = new StoriesActivations(_factory.Weights.Config, 1, ids.Length);
      new StoriesTransformer(new ManagedMatMul(1), 1).Forward(_factory.Weights, ids, 1, ids.Length, activations, lastOnly: true);
      return (activations, ids.Length);
   }

   [Fact]
   public async Task EveryBlockAndHeadEqualsTheAttentionOfADirectForwardPass()
   {
      var config = _factory.Weights.Config;
      var (direct, t) = Direct(Text);

      for (var block = 0; block < config.Blocks; block++)
      {
         var result = await Attention(new { text = Text, block });
         Assert.Equal(t, result.GetProperty("tokenCount").GetInt32());
         Assert.Equal(block, result.GetProperty("block").GetInt32());
         var heads = result.GetProperty("heads").EnumerateArray().ToArray();
         Assert.Equal(config.Heads, heads.Length);

         foreach (var head in heads)
         {
            var h = head.GetProperty("head").GetInt32();
            var matrix = Matrix(head);
            Assert.Equal(t, matrix.Length);
            for (var i = 0; i < t; i++)
               for (var j = 0; j < t; j++)
                  Assert.Equal(Math.Round((double)direct.Blocks[block].Attention[(h * t * t) + (i * t) + j], AttentionEndpoints.Decimals), matrix[i][j], 12);
         }
      }
   }

   [Fact]
   public async Task TheModelDescriptionListsTheBlocksAndHeadsTheScreenOffers()
   {
      var model = await _client.GetFromJsonAsync<JsonElement>("/api/stories/model");
      var config = model.GetProperty("config");
      var result = await Attention(new { text = Text });
      Assert.Equal(config.GetProperty("blocks").GetInt32(), result.GetProperty("blocks").GetInt32());
      Assert.Equal(config.GetProperty("heads").GetInt32(), result.GetProperty("headCount").GetInt32());
   }

   [Fact]
   public async Task WeightsAreCausalAndRowsSumToOneAndTheFirstRowIsOneThenZeros()
   {
      var result = await Attention(new { text = Text, block = 0 });
      foreach (var head in result.GetProperty("heads").EnumerateArray())
      {
         var m = Matrix(head);
         for (var i = 0; i < m.Length; i++)
         {
            Assert.Equal(1.0, m[i].Sum(), 1e-3);
            for (var j = i + 1; j < m.Length; j++)
               Assert.Equal(0.0, m[i][j]); // exactly zero above the diagonal
         }

         Assert.Equal(1.0, m[0][0]);
      }
   }

   [Fact]
   public async Task ChosenHeadsAreReturnedInTheOrderAsked()
   {
      var result = await Attention(new { text = Text, block = 0, heads = new[] { 1, 0 } });
      Assert.Equal([1, 0], result.GetProperty("heads").EnumerateArray().Select(h => h.GetProperty("head").GetInt32()));
   }

   [Fact]
   public async Task TheSameRequestGivesTheSameResponse()
   {
      object request = new { text = Text, block = 0, heads = new[] { 0, 1 } };
      var first = await (await _client.PostAsJsonAsync("/api/stories/attention", request)).Content.ReadAsStringAsync();
      var second = await (await _client.PostAsJsonAsync("/api/stories/attention", request)).Content.ReadAsStringAsync();
      Assert.Equal(first, second);
   }

   [Fact]
   public async Task TokensCarryIdDisplayAndPieceIndex()
   {
      var result = await Attention(new { text = "Once upon a time" });
      var tokens = result.GetProperty("tokens").EnumerateArray().ToArray();
      var expected = _factory.Tokenizer.EncodePieces("Once upon a time").SelectMany((piece, index) => piece.Select(id => (id, index))).ToArray();
      Assert.Equal(expected.Select(e => e.id), tokens.Select(t => t.GetProperty("id").GetInt32()));
      Assert.Equal(expected.Select(e => e.index), tokens.Select(t => t.GetProperty("pieceIndex").GetInt32()));
      Assert.Equal(expected.Select(e => _factory.Tokenizer.TokenText(e.id)), tokens.Select(t => t.GetProperty("display").GetString()));
   }

   [Fact]
   public async Task TopPerRowAndTheLabelMatchTheWeights()
   {
      var result = await Attention(new { text = Text, block = 0 });
      var (direct, t) = Direct(Text);
      foreach (var head in result.GetProperty("heads").EnumerateArray())
      {
         var m = Matrix(head);
         var tops = head.GetProperty("topPerRow").EnumerateArray().ToArray();
         Assert.Equal(t, tops.Length);
         for (var i = 0; i < t; i++)
         {
            var index = tops[i].GetProperty("index").GetInt32();
            Assert.Equal(m[i].Max(), m[i][index], 12);
            Assert.Equal(m[i][index], tops[i].GetProperty("weight").GetDouble(), 12);
         }

         var h = head.GetProperty("head").GetInt32();
         var label = AttentionSummary.Label(direct.Blocks[0].Attention.AsSpan(h * t * t, t * t), t);
         Assert.Equal(label.Code, head.GetProperty("label").GetString());
         Assert.Equal(label.Description, head.GetProperty("description").GetString());
      }

      var rule = result.GetProperty("summaryRule");
      Assert.Equal(AttentionSummary.FirstTokenThreshold, rule.GetProperty("firstTokenThreshold").GetDouble());
      Assert.Equal(AttentionSummary.RuleText, rule.GetProperty("text").GetString());
   }

   [Fact]
   public async Task OneTokenIsItsOwnWholeRow()
   {
      var result = await Attention(new { text = "a" });
      var head = result.GetProperty("heads")[0];
      Assert.Equal([[1.0]], Matrix(head));
      Assert.Equal(0, head.GetProperty("topPerRow")[0].GetProperty("index").GetInt32());
   }

   [Fact]
   public async Task EmptyTextGivesAnEmptyResultNotAnError()
   {
      foreach (var text in new string?[] { "", null })
      {
         var result = await Attention(new { text });
         Assert.Equal(0, result.GetProperty("tokenCount").GetInt32());
         Assert.Empty(result.GetProperty("heads").EnumerateArray());
         Assert.Empty(result.GetProperty("tokens").EnumerateArray());
      }
   }

   [Fact]
   public async Task TheTokenLimitIsTheContextLengthAndTheErrorNamesTheField()
   {
      var context = _factory.Weights.Config.Context;
      Assert.Equal(HttpStatusCode.OK, (await _client.PostAsJsonAsync("/api/stories/attention", new { text = new string('a', context) })).StatusCode);

      // 'aaaa...' of different lengths: find a text with context + 1 tokens. Separate letters with spaces are one token each at least.
      var tooLong = string.Join(' ', Enumerable.Repeat("Q", context + 1));
      Assert.True(_factory.Tokenizer.Encode(tooLong).Length > context);
      var response = await _client.PostAsJsonAsync("/api/stories/attention", new { text = tooLong });
      Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
      var errors = (await response.Content.ReadFromJsonAsync<JsonElement>()).GetProperty("errors");
      Assert.Contains($"{context} at most", errors.GetProperty("text")[0].GetString(), StringComparison.Ordinal);
   }

   [Fact]
   public async Task EveryInvalidFieldIsNamed()
   {
      var response = await _client.PostAsJsonAsync("/api/stories/attention", new
      {
         text = new string('a', RequestLimitsMaxChars + 1),
         block = 99,
         heads = new[] { 0, 7 },
      });
      Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
      var errors = (await response.Content.ReadFromJsonAsync<JsonElement>()).GetProperty("errors");
      foreach (var field in new[] { "text", "block", "heads" })
         Assert.True(errors.TryGetProperty(field, out _), field);

      Assert.Equal(HttpStatusCode.BadRequest, (await _client.PostAsJsonAsync("/api/stories/attention", new { text = "a", block = -1 })).StatusCode);
      Assert.Equal(HttpStatusCode.BadRequest, (await _client.PostAsJsonAsync("/api/stories/attention", new { text = "a", heads = new[] { 0, 0 } })).StatusCode);
   }

   private static int RequestLimitsMaxChars => Llm.Stories.Api.Model.RequestLimits.MaxTextChars;

   [Fact]
   public async Task WithoutAModelTheAnswerIs503()
   {
      using var factory = new StoriesApiFactory(Fixture.OnlyTokenizer);
      var response = await factory.CreateClient().PostAsJsonAsync("/api/stories/attention", new { text = "x" });
      Assert.Equal(HttpStatusCode.ServiceUnavailable, response.StatusCode);
   }

   [Fact]
   public async Task AFullContextResponseIsSmallAndQuick()
   {
      var context = _factory.Weights.Config.Context;
      var text = string.Join(' ', Enumerable.Repeat("Q", context)); // at least `context` tokens; trim to exactly the limit below
      var ids = _factory.Tokenizer.Encode(text);
      var exact = ids.Length > context ? string.Join(' ', Enumerable.Repeat("Q", context / 2)) : text;
      Assert.True(_factory.Tokenizer.Encode(exact).Length <= context);

      var watch = Stopwatch.StartNew();
      var response = await _client.PostAsJsonAsync("/api/stories/attention", new { text = exact });
      var body = await response.Content.ReadAsStringAsync();
      watch.Stop();

      Assert.Equal(HttpStatusCode.OK, response.StatusCode);

      // A full-context row still sums to 1 within 1e-3 after rounding (this is why weights keep 5 decimals).
      var rows = JsonDocument.Parse(body).RootElement.GetProperty("heads").EnumerateArray()
         .SelectMany(h => h.GetProperty("weights").EnumerateArray())
         .Select(r => r.EnumerateArray().Sum(v => v.GetDouble()));
      Assert.All(rows, sum => Assert.InRange(sum, 1 - 1e-3, 1 + 1e-3));
      Assert.True(Encoding.UTF8.GetByteCount(body) < 2_000_000, $"the response was {body.Length} characters");
      Assert.True(watch.Elapsed < TimeSpan.FromSeconds(5), $"it took {watch.Elapsed}");
   }
}
