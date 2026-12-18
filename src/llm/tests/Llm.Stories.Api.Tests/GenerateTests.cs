using System.Net;
using System.Net.Http.Json;
using System.Text;
using System.Text.Json;
using Llm.Stories.Api.Model;
using Llm.Stories.Trainer;

namespace Llm.Stories.Api.Tests;

public class GenerateTests : IClassFixture<StoriesApiFactory>
{
   private readonly StoriesApiFactory _factory;
   private readonly HttpClient _client;

   public GenerateTests(StoriesApiFactory factory)
   {
      _factory = factory;
      _client = factory.CreateClient();
   }

   private static async Task<(HttpStatusCode Status, string Body)> Post(HttpClient client, object request)
   {
      var response = await client.PostAsJsonAsync("/api/stories/generate", request);
      return (response.StatusCode, await response.Content.ReadAsStringAsync());
   }

   private static JsonElement[] Records(string body) =>
      body.Split('\n', StringSplitOptions.RemoveEmptyEntries).Select(l => JsonDocument.Parse(l).RootElement.Clone()).ToArray();

   private static string Type(JsonElement record) => record.GetProperty("type").GetString()!;

   [Fact]
   public async Task TheStreamIsStartedThenOneStepPerTokenThenCompleted()
   {
      var (status, body) = await Post(_client, new { prompt = "Once upon a time", seed = 3, maxTokens = 12, topK = 5, temperature = 0.9 });

      Assert.Equal(HttpStatusCode.OK, status);
      var records = Records(body);
      Assert.Equal("started", Type(records[0]));
      Assert.Equal("completed", Type(records[^1]));
      Assert.All(records[1..^1], r => Assert.Equal("step", Type(r)));
      Assert.Single(records, r => Type(r) is "completed" or "error");

      var started = records[0];
      Assert.Equal(12, started.GetProperty("totalSteps").GetInt32());
      Assert.Equal(16, started.GetProperty("contextLength").GetInt32());
      var promptTokens = started.GetProperty("promptTokens").EnumerateArray().ToArray();
      Assert.Equal(_factory.Tokenizer.Encode("Once upon a time"), promptTokens.Select(t => t.GetProperty("id").GetInt32()));
      Assert.Equal(_factory.Tokenizer.TokenText(promptTokens[0].GetProperty("id").GetInt32()), promptTokens[0].GetProperty("display").GetString());

      var steps = records[1..^1];
      Assert.Equal(12, steps.Length);
      Assert.Equal(Enumerable.Range(0, 12), steps.Select(s => s.GetProperty("step").GetInt32()));

      var completed = records[^1];
      Assert.Equal(12, completed.GetProperty("generatedTokens").GetInt32());
      Assert.Equal("length", completed.GetProperty("finishReason").GetString());
   }

   [Fact]
   public async Task TheCompletedTextIsTheStepTextsJoinedAndDecodesTheStepIds()
   {
      var (_, body) = await Post(_client, new { prompt = "Once", seed = 8, maxTokens = 25, temperature = 1.2 });
      var records = Records(body);
      var steps = records[1..^1];

      // The step texts joined are the story, plus whatever the decoder still held back at the end (an incomplete
      // character becomes a replacement character, which is not a step of its own).
      var joined = string.Concat(steps.Select(s => s.GetProperty("text").GetString()));
      Assert.StartsWith(joined, records[^1].GetProperty("text").GetString(), StringComparison.Ordinal);
      Assert.Equal(_factory.Tokenizer.Decode(steps.Select(s => s.GetProperty("tokenId").GetInt32()).ToArray()), records[^1].GetProperty("text").GetString());
      Assert.All(steps, s => Assert.Equal(_factory.Tokenizer.TokenText(s.GetProperty("tokenId").GetInt32()), s.GetProperty("display").GetString()));
   }

   [Fact]
   public async Task TheSameRequestGivesAByteIdenticalStreamAndAnotherSeedDiffers()
   {
      var request = new { prompt = "The dog", seed = 11, maxTokens = 30, temperature = 1.0, topK = 20, candidates = 5 };
      var first = await Post(_client, request);
      var second = await Post(_client, request);
      var other = await Post(_client, new { prompt = "The dog", seed = 12, maxTokens = 30, temperature = 1.0, topK = 20, candidates = 5 });

      Assert.Equal(first.Body, second.Body);
      Assert.NotEqual(first.Body, other.Body);
   }

   [Fact]
   public async Task CandidatesAreSortedConsistentWithTopKAndWithTheChosenToken()
   {
      var (_, body) = await Post(_client, new { prompt = "Once", seed = 5, maxTokens = 15, temperature = 1.0, topK = 3, candidates = 8 });
      var steps = Records(body)[1..^1];

      foreach (var step in steps)
      {
         var candidates = step.GetProperty("candidates").EnumerateArray().ToArray();
         Assert.Equal(8, candidates.Length);

         var probabilities = candidates.Select(c => c.GetProperty("probability").GetDouble()).ToArray();
         for (var i = 1; i < probabilities.Length; i++)
            Assert.True(probabilities[i] <= probabilities[i - 1]);
         Assert.True(probabilities.Sum() <= 1.0 + 1e-9);

         // Only the first three (top-k) are kept.
         Assert.Equal(candidates.Select((_, i) => i < 3), candidates.Select(c => c.GetProperty("keptByTopK").GetBoolean()));
         Assert.All(candidates, c => Assert.Equal(_factory.Tokenizer.TokenText(c.GetProperty("tokenId").GetInt32()), c.GetProperty("display").GetString()));

         // The chosen token is among the kept ones, and its probability is the one listed for it.
         var chosen = step.GetProperty("tokenId").GetInt32();
         var entry = candidates.Take(3).Single(c => c.GetProperty("tokenId").GetInt32() == chosen);
         Assert.Equal(entry.GetProperty("probability").GetDouble(), step.GetProperty("probability").GetDouble(), 12);
         Assert.True(step.GetProperty("sampledProbability").GetDouble() >= step.GetProperty("probability").GetDouble() - 1e-9);
      }
   }

   [Fact]
   public async Task WithoutCandidatesTheListIsEmptyButTheProbabilityIsStillThere()
   {
      var (_, body) = await Post(_client, new { prompt = "Once", seed = 5, maxTokens = 4, candidates = 0 });
      var step = Records(body)[1];

      Assert.Empty(step.GetProperty("candidates").EnumerateArray());
      Assert.InRange(step.GetProperty("probability").GetDouble(), 1e-12, 1);
   }

   [Fact]
   public async Task ReportingCandidatesDoesNotChangeTheStory()
   {
      var with = Records((await Post(_client, new { prompt = "Once", seed = 9, maxTokens = 25, candidates = 10 })).Body)[^1];
      var without = Records((await Post(_client, new { prompt = "Once", seed = 9, maxTokens = 25, candidates = 0 })).Body)[^1];
      Assert.Equal(with.GetProperty("text").GetString(), without.GetProperty("text").GetString());
   }

   [Fact]
   public async Task TheContextStartMovesWhenTheTextOutgrowsTheWindow()
   {
      var (_, body) = await Post(_client, new { prompt = new string('a', 20), seed = 1, maxTokens = 6 });
      var starts = Records(body)[1..^1].Select(s => s.GetProperty("contextStart").GetInt32()).ToArray();

      // The 20-character prompt is a few tokens; the window is 16 tokens, so it starts at 0 until it is full, then slides.
      var promptTokens = _factory.Tokenizer.Encode(new string('a', 20)).Length;
      Assert.Equal(Enumerable.Range(0, 6).Select(i => Math.Max(0, promptTokens + i - 16)), starts);
   }

   [Fact]
   public async Task AnEmptyPromptStartsFromTheEndToken()
   {
      var (status, body) = await Post(_client, new { seed = 1, maxTokens = 5 });
      var records = Records(body);

      Assert.Equal(HttpStatusCode.OK, status);
      Assert.Equal([256], records[0].GetProperty("promptTokens").EnumerateArray().Select(t => t.GetProperty("id").GetInt32()));
      Assert.Equal("completed", Type(records[^1]));
   }

   [Fact]
   public async Task UnicodePromptsWork()
   {
      var (status, body) = await Post(_client, new { prompt = "café 😀 日本語", seed = 2, maxTokens = 8 });
      Assert.Equal(HttpStatusCode.OK, status);
      Assert.Equal("completed", Type(Records(body)[^1]));
   }

   [Fact]
   public async Task TheEndOfStoryTokenGivesCompletedNotAStep()
   {
      using var heavy = new StoriesApiFactory(Fixture.EndHeavy);
      var (_, body) = await Post(heavy.CreateClient(), new { prompt = "Once upon a time", seed = 1, maxTokens = 50 });
      var records = Records(body);

      Assert.Equal(2, records.Length);
      Assert.Equal("started", Type(records[0]));
      Assert.Equal("completed", Type(records[1]));
      Assert.Equal("endOfStory", records[1].GetProperty("finishReason").GetString());
      Assert.Equal(0, records[1].GetProperty("generatedTokens").GetInt32());
      Assert.Equal("", records[1].GetProperty("text").GetString());
   }

   [Fact]
   public async Task TheCompletedTextEqualsWhatTheGenerateCommandPrintsForTheSameSettings()
   {
      const string prompt = "Once upon a time, a little dog";
      var (_, body) = await Post(_client, new { prompt, seed = 3, maxTokens = 40, topK = 5, temperature = 0.9 });
      var completed = Records(body)[^1];

      var output = new StringWriter();
      var error = new StringWriter();
      var code = Cli.Run(
         ["generate", "--weights", _factory.WeightsPath, "--tokenizer", _factory.TokenizerPath, "--prompt", prompt, "--seed", "3", "--top-k", "5", "--temperature", "0.9", "--max-tokens", "40", "--managed"],
         output,
         error);

      Assert.True(code == 0, error.ToString());
      var printed = output.ToString();
      var story = printed[..printed.LastIndexOf(output.NewLine + "[", StringComparison.Ordinal)];
      Assert.Equal(story, prompt + completed.GetProperty("text").GetString());
   }

   // ---- validation ----

   [Fact]
   public async Task BoundaryValuesAreAccepted()
   {
      foreach (var request in new object[]
      {
         new { prompt = "x", temperature = RequestLimits.MaxTemperature, maxTokens = 3 },
         new { prompt = "x", temperature = 0.001, maxTokens = RequestLimits.MinMaxTokens },
         new { prompt = "x", topK = 0, maxTokens = 3 },
         new { prompt = "x", topK = _factory.Tokenizer.VocabSize, maxTokens = 3 },
         new { prompt = "x", seed = 0, maxTokens = 3 },
         new { prompt = "x", seed = RequestLimits.MaxSeed, maxTokens = 3 },
         new { prompt = "x", candidates = RequestLimits.MaxCandidates, maxTokens = 3 },
         new { prompt = new string('a', RequestLimits.MaxTextChars), maxTokens = 3 },
      })
      {
         var (status, _) = await Post(_client, request);
         Assert.Equal(HttpStatusCode.OK, status);
      }

      var (maxStatus, maxBody) = await Post(_client, new { prompt = "x", maxTokens = RequestLimits.MaxMaxTokens });
      Assert.Equal(HttpStatusCode.OK, maxStatus);
      Assert.Equal(RequestLimits.MaxMaxTokens, Records(maxBody)[^1].GetProperty("generatedTokens").GetInt32());
   }

   [Theory]
   [InlineData("temperature", 0.0)]
   [InlineData("temperature", -1.0)]
   [InlineData("temperature", 2.01)]
   [InlineData("topK", -1)]
   [InlineData("maxTokens", 0)]
   [InlineData("maxTokens", 513)]
   [InlineData("seed", -1)]
   [InlineData("candidates", -1)]
   [InlineData("candidates", 21)]
   public async Task OutOfRangeValuesAreRefusedNamingTheField(string field, double value)
   {
      var request = new Dictionary<string, object> { ["prompt"] = "x", [field] = value };
      var response = await _client.PostAsJsonAsync("/api/stories/generate", request);

      Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
      var problem = await response.Content.ReadFromJsonAsync<JsonElement>();
      Assert.True(problem.GetProperty("errors").TryGetProperty(field, out _), $"errors should name '{field}'");
   }

   [Fact]
   public async Task EveryInvalidFieldIsReportedTogether()
   {
      var response = await _client.PostAsJsonAsync("/api/stories/generate", new
      {
         prompt = new string('a', RequestLimits.MaxTextChars + 1),
         temperature = 0.0,
         topK = _factory.Tokenizer.VocabSize + 1,
         seed = -5,
         maxTokens = 0,
         candidates = 99,
      });

      Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
      var errors = (await response.Content.ReadFromJsonAsync<JsonElement>()).GetProperty("errors");
      foreach (var field in new[] { "prompt", "temperature", "topK", "seed", "maxTokens", "candidates" })
         Assert.True(errors.TryGetProperty(field, out _), $"errors should name '{field}'");
   }

   // ---- bounded work and cancellation ----

   [Fact]
   public async Task AThirdConcurrentGenerationGets503BusyAndASlotFreesWhenOneEnds()
   {
      using var factory = new StoriesApiFactory();
      var gate = factory.Service.Gate;
      Assert.True(gate.Wait(0));
      Assert.True(gate.Wait(0)); // both slots taken, as two running generations would hold them

      var client = factory.CreateClient();
      var busy = await client.PostAsJsonAsync("/api/stories/generate", new { prompt = "x", maxTokens = 3 });
      Assert.Equal(HttpStatusCode.ServiceUnavailable, busy.StatusCode);
      var problem = await busy.Content.ReadFromJsonAsync<JsonElement>();
      Assert.Equal("busy", problem.GetProperty("code").GetString());

      gate.Release();
      var ok = await client.PostAsJsonAsync("/api/stories/generate", new { prompt = "x", maxTokens = 3 });
      Assert.Equal(HttpStatusCode.OK, ok.StatusCode);
      await ok.Content.ReadAsStringAsync();

      gate.Release();
      Assert.Equal(RequestLimits.MaxConcurrentGenerations, gate.CurrentCount);
   }

   [Fact]
   public async Task TheSlotIsFreedWhenValidationFailsAndAfterACompleteRun()
   {
      using var factory = new StoriesApiFactory();
      var client = factory.CreateClient();
      var gate = factory.Service.Gate;

      await client.PostAsJsonAsync("/api/stories/generate", new { prompt = "x", maxTokens = 0 });
      Assert.Equal(RequestLimits.MaxConcurrentGenerations, gate.CurrentCount);

      await Post(client, new { prompt = "x", maxTokens = 5 });
      Assert.Equal(RequestLimits.MaxConcurrentGenerations, gate.CurrentCount);
   }

   [Fact]
   public async Task AClientThatLeavesStopsTheGenerationBeforeItFinishes()
   {
      using var factory = new StoriesApiFactory();
      var client = factory.CreateClient();
      var gate = factory.Service.Gate;

      using var request = new HttpRequestMessage(HttpMethod.Post, "/api/stories/generate")
      {
         Content = JsonContent.Create(new { prompt = "Once upon a time", maxTokens = 512, seed = 1 }),
      };
      using var response = await client.SendAsync(request, HttpCompletionOption.ResponseHeadersRead);
      await using var stream = await response.Content.ReadAsStreamAsync();
      using var reader = new StreamReader(stream, Encoding.UTF8);
      await reader.ReadLineAsync(); // started
      await reader.ReadLineAsync(); // first step
      response.Dispose();

      for (var waited = 0; gate.CurrentCount < RequestLimits.MaxConcurrentGenerations && waited < 100; waited++)
         await Task.Delay(50);
      Assert.Equal(RequestLimits.MaxConcurrentGenerations, gate.CurrentCount);
   }
}
