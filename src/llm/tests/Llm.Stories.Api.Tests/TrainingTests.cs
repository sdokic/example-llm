using System.Globalization;
using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using Llm.Stories.Api.Model;
using Llm.Stories.Core.Model;
using Llm.Stories.Core.Training;
using Llm.Stories.Trainer.Training;

namespace Llm.Stories.Api.Tests;

/// <summary>The recorded training run and the copy check (case 030). Each test has its own factory, so its own folder and cache.</summary>
public class TrainingTests : IDisposable
{
   private const string Copied = "the little dog ran to the park and played with a ball all day long";
   private const string Slice = "Once upon a time. " + Copied + ". Then it was night. The end.";

   private readonly StoriesApiFactory _factory = new();
   private readonly HttpClient _client;

   public TrainingTests() => _client = _factory.CreateClient();

   public void Dispose()
   {
      _client.Dispose();
      _factory.Dispose();
   }

   private void WriteCheckpoint(int step = 6000, double initial = 8.3, double last = 2.5, double train = 2.3, double seconds = 2180.3)
   {
      var weights = new StoriesWeights(StoriesApiFactory.TinyConfig with { Vocab = _factory.Tokenizer.VocabSize });
      var adam = new StoriesAdam(weights.Data.Length);
      var options = new TrainOptions { Seed = 42, Steps = 6000, Batch = 16, LearningRate = 0.002, WarmupSteps = null, ClipNorm = 1.0 };
      Checkpoint.Write(_factory.CheckpointPath, new CheckpointHeader(step, 42, options, weights.Config, _factory.Tokenizer.Identity, initial, train, last, seconds), weights, adam);
   }

   private void WriteLog(params string[] rows) =>
      File.WriteAllLines(_factory.TrainLogPath, new[] { "step,learning_rate,train_loss,grad_norm,tokens_per_second,elapsed_seconds,validation_loss" }.Concat(rows));

   private async Task<JsonElement> Run()
   {
      var response = await _client.GetAsync("/api/stories/training-run");
      Assert.Equal(HttpStatusCode.OK, response.StatusCode);
      return await response.Content.ReadFromJsonAsync<JsonElement>();
   }

   // ---- training-run ----

   [Fact]
   public async Task TheRunIsReadFromTheCheckpointHeaderAndTheLog()
   {
      WriteCheckpoint();
      WriteLog("50,0.000333,7.7,1.3,7569.3,13.5,", "250,0.0013,4.1,0.8,5851.9,95.9,5.02", "6000,0.0002,2.33,0.84,6707.0,2180.3,2.5207");
      File.WriteAllText(_factory.TrainTokensInfoPath, "{ \"stories\": 22175, \"tokens\": 5014130 }");

      var result = await Run();
      Assert.True(result.GetProperty("available").GetBoolean());
      var run = result.GetProperty("run");

      var config = _factory.Weights.Config;
      Assert.Equal(6000, run.GetProperty("step").GetInt32());
      Assert.Equal(16 * config.Context, run.GetProperty("tokensPerStep").GetInt32());
      Assert.Equal(6000L * 16 * config.Context, run.GetProperty("tokensSeen").GetInt64());
      Assert.Equal(8.3, run.GetProperty("initialValidationLoss").GetDouble());
      Assert.Equal(2.5, run.GetProperty("finalValidationLoss").GetDouble());
      Assert.Equal(2180.3, run.GetProperty("elapsedSeconds").GetDouble());
      Assert.Equal(_factory.Tokenizer.Identity, run.GetProperty("tokenizerIdentity").GetString());
      Assert.Equal(new StoriesSpec(config).Total, run.GetProperty("parameterCount").GetInt32());

      var options = run.GetProperty("options");
      Assert.Equal(42, options.GetProperty("seed").GetInt64());
      Assert.Equal(6000, options.GetProperty("steps").GetInt32());
      Assert.Equal(16, options.GetProperty("batch").GetInt32());
      Assert.Equal(0.002, options.GetProperty("learningRate").GetDouble());
      Assert.Equal(300, options.GetProperty("warmupSteps").GetInt32()); // 5% of the steps, resolved
      Assert.Equal(1.0, options.GetProperty("clipNorm").GetDouble());

      Assert.Equal(22175, run.GetProperty("trainData").GetProperty("stories").GetInt32());
      Assert.Equal(5014130L, run.GetProperty("trainData").GetProperty("tokens").GetInt64());
      Assert.Equal(JsonValueKind.Null, run.GetProperty("validationData").ValueKind); // not recorded
   }

   [Fact]
   public async Task PerplexitiesAreTheExponentialOfTheLossesAndTheUniformLossIsLnOfTheVocabulary()
   {
      WriteCheckpoint(initial: 8.3, last: 2.5);
      WriteLog("50,0.0003,7.7,1.3,7569.3,13.5,");

      var run = (await Run()).GetProperty("run");
      var vocab = _factory.Tokenizer.VocabSize;
      Assert.Equal(Math.Log(vocab), run.GetProperty("uniformLoss").GetDouble(), 12);
      Assert.Equal(vocab, run.GetProperty("uniformPerplexity").GetDouble(), 9);
      Assert.Equal(Math.Exp(8.3), run.GetProperty("initialPerplexity").GetDouble(), 9);
      Assert.Equal(Math.Exp(2.5), run.GetProperty("finalPerplexity").GetDouble(), 9);
   }

   [Fact]
   public async Task RowsKeepTheFileOrderAndAMissingValidationLossIsNull()
   {
      WriteCheckpoint();
      WriteLog("50,0.0003,7.7,1.3,7569.3,13.5,", "250,0.0013,4.1,0.8,5851.9,95.9,5.02", "300,0.002,3.9,0.7,5800.0,110.2,");

      var run = (await Run()).GetProperty("run");
      var rows = run.GetProperty("rows").EnumerateArray().ToArray();
      Assert.Equal([50, 250, 300], rows.Select(r => r.GetProperty("step").GetInt32()));
      Assert.Equal(JsonValueKind.Null, rows[0].GetProperty("validationLoss").ValueKind);
      Assert.Equal(5.02, rows[1].GetProperty("validationLoss").GetDouble());
      Assert.Equal(0.0013, rows[1].GetProperty("learningRate").GetDouble());
      Assert.Equal(4.1, rows[1].GetProperty("trainLoss").GetDouble());
      Assert.Equal(0.8, rows[1].GetProperty("gradNorm").GetDouble());
      Assert.Equal(5851.9, rows[1].GetProperty("tokensPerSecond").GetDouble());
      Assert.Equal(95.9, rows[1].GetProperty("elapsedSeconds").GetDouble());
      Assert.Equal(0, run.GetProperty("skippedRows").GetInt32());
      Assert.False(run.GetProperty("rowsTruncated").GetBoolean());
   }

   [Fact]
   public async Task AtMostTheRowLimitIsReturnedAndTheResponseSaysSo()
   {
      WriteCheckpoint();
      WriteLog(Enumerable.Range(1, TrainLogReader.MaxRows + 20).Select(i => string.Create(CultureInfo.InvariantCulture, $"{i},0.001,3.0,0.5,5000,{i},")).ToArray());

      var run = (await Run()).GetProperty("run");
      Assert.Equal(TrainLogReader.MaxRows, run.GetProperty("rows").GetArrayLength());
      Assert.True(run.GetProperty("rowsTruncated").GetBoolean());
      Assert.Equal(1, run.GetProperty("rows")[0].GetProperty("step").GetInt32());
   }

   [Fact]
   public async Task AMalformedLineIsSkippedAndCounted()
   {
      WriteCheckpoint();
      WriteLog("50,0.0003,7.7,1.3,7569.3,13.5,", "this is not a row", "100,abc,6.0,0.8,6600,29,", "150,0.0005,5.0,0.8,6600,40,");

      var run = (await Run()).GetProperty("run");
      Assert.Equal([50, 150], run.GetProperty("rows").EnumerateArray().Select(r => r.GetProperty("step").GetInt32()));
      Assert.Equal(2, run.GetProperty("skippedRows").GetInt32());
   }

   [Theory]
   [InlineData(true, false, "log-missing")]
   [InlineData(false, true, "checkpoint-missing")]
   [InlineData(false, false, "checkpoint-missing")]
   public async Task MissingFilesGiveAvailableFalseWithTheReasonAndTheCommands(bool checkpoint, bool log, string code)
   {
      if (checkpoint)
         WriteCheckpoint();
      if (log)
         WriteLog("50,0.0003,7.7,1.3,7569.3,13.5,");

      var result = await Run();
      Assert.False(result.GetProperty("available").GetBoolean());
      Assert.Equal(code, result.GetProperty("reasonCode").GetString());
      Assert.False(string.IsNullOrWhiteSpace(result.GetProperty("reason").GetString()));
      Assert.Contains(result.GetProperty("howToFix").EnumerateArray(), c => c.GetString()!.Contains("train", StringComparison.Ordinal));
      Assert.Equal(JsonValueKind.Null, result.GetProperty("run").ValueKind);
   }

   [Fact]
   public async Task ABrokenCheckpointOrLogIsReportedNotThrown()
   {
      File.WriteAllText(_factory.CheckpointPath, "not a checkpoint");
      WriteLog("50,0.0003,7.7,1.3,7569.3,13.5,");
      Assert.Equal("checkpoint-invalid", (await Run()).GetProperty("reasonCode").GetString());

      WriteCheckpoint();
      File.WriteAllText(_factory.TrainLogPath, "a,b,c\n1,2,3\n");
      Assert.Equal("log-invalid", (await Run()).GetProperty("reasonCode").GetString());
   }

   [Fact]
   public async Task ANewerRunShowsUpWithoutARestart()
   {
      WriteCheckpoint(step: 100);
      WriteLog("50,0.0003,7.7,1.3,7569.3,13.5,");
      Assert.Equal(100, (await Run()).GetProperty("run").GetProperty("step").GetInt32());
      WriteCheckpoint(step: 200);
      Assert.Equal(200, (await Run()).GetProperty("run").GetProperty("step").GetInt32());
   }

   [Fact]
   public async Task WithoutAModelTrainingRunAnswers503()
   {
      using var factory = new StoriesApiFactory(Fixture.OnlyTokenizer);
      Assert.Equal(HttpStatusCode.ServiceUnavailable, (await factory.CreateClient().GetAsync("/api/stories/training-run")).StatusCode);
   }

   // ---- copy-check ----

   private async Task<HttpResponseMessage> Check(object request) => await _client.PostAsJsonAsync("/api/stories/copy-check", request);

   private async Task<JsonElement> CheckOk(object request)
   {
      var response = await Check(request);
      Assert.Equal(HttpStatusCode.OK, response.StatusCode);
      return await response.Content.ReadFromJsonAsync<JsonElement>();
   }

   [Fact]
   public async Task ACopiedPassageIsFoundWithItsRangeAndLength()
   {
      File.WriteAllText(_factory.SlicePath, Slice);
      var text = "zzzz," + Copied + ",qqqq";
      var result = await CheckOk(new { text, windowChars = 20 });

      Assert.Equal(text.Length, result.GetProperty("textLength").GetInt32());
      Assert.Equal(20, result.GetProperty("windowChars").GetInt32());
      Assert.Equal(text.Length - 19, result.GetProperty("windows").GetInt32());
      Assert.Equal(Copied.Length - 19, result.GetProperty("matchingWindows").GetInt32());
      Assert.Equal(Copied.Length, result.GetProperty("longestPassage").GetInt32());
      Assert.Equal(Copied, result.GetProperty("longestPassageText").GetString());
      var range = Assert.Single(result.GetProperty("copiedRanges").EnumerateArray());
      Assert.Equal(5, range.GetProperty("start").GetInt32());
      Assert.Equal(Copied.Length, range.GetProperty("length").GetInt32());
   }

   [Fact]
   public async Task AnUnrelatedTextReportsZeroAndShortTextHasNoWindows()
   {
      File.WriteAllText(_factory.SlicePath, Slice);

      var unrelated = await CheckOk(new { text = "A completely different story about a robot who painted the moon blue." });
      Assert.Equal(0, unrelated.GetProperty("matchingWindows").GetInt32());
      Assert.Equal(0, unrelated.GetProperty("longestPassage").GetInt32());
      Assert.Empty(unrelated.GetProperty("copiedRanges").EnumerateArray());
      Assert.True(unrelated.GetProperty("windows").GetInt32() > 0);
      Assert.Equal(40, unrelated.GetProperty("windowChars").GetInt32()); // the default

      var shortText = await CheckOk(new { text = "short" });
      Assert.Equal(0, shortText.GetProperty("windows").GetInt32());
   }

   [Fact]
   public async Task TheSliceIsReadOnceAndKept()
   {
      File.WriteAllText(_factory.SlicePath, Slice);
      var cache = (SliceCache)_factory.Services.GetService(typeof(SliceCache))!;
      var first = await CheckOk(new { text = Copied, windowChars = 20 });
      var second = await CheckOk(new { text = Copied, windowChars = 20 });

      Assert.Equal(1, cache.LoadCount);
      Assert.Equal(first.GetRawText(), second.GetRawText());
   }

   [Fact]
   public async Task EveryInvalidFieldIsNamed()
   {
      File.WriteAllText(_factory.SlicePath, Slice);
      var response = await Check(new { text = new string('a', RequestLimits.MaxCopyCheckChars + 1), windowChars = 5 });
      Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
      var errors = (await response.Content.ReadFromJsonAsync<JsonElement>()).GetProperty("errors");
      Assert.True(errors.TryGetProperty("text", out _));
      Assert.True(errors.TryGetProperty("windowChars", out _));

      Assert.Equal(HttpStatusCode.BadRequest, (await Check(new { text = "x", windowChars = 201 })).StatusCode);
      Assert.Equal(HttpStatusCode.OK, (await Check(new { text = new string('a', RequestLimits.MaxCopyCheckChars), windowChars = 10 })).StatusCode);
   }

   [Fact]
   public async Task AMissingSliceGives503WithTheCodeAndTheCommand()
   {
      var response = await Check(new { text = Copied });
      Assert.Equal(HttpStatusCode.ServiceUnavailable, response.StatusCode);
      var problem = await response.Content.ReadFromJsonAsync<JsonElement>();
      Assert.Equal("slice-unavailable", problem.GetProperty("code").GetString());
      Assert.Contains(problem.GetProperty("howToFix").EnumerateArray(), c => c.GetString()!.Contains("make-slices", StringComparison.Ordinal));
   }

   [Fact]
   public async Task WithoutAModelCopyCheckAnswers503ModelUnavailable()
   {
      using var factory = new StoriesApiFactory(Fixture.OnlyTokenizer);
      var response = await factory.CreateClient().PostAsJsonAsync("/api/stories/copy-check", new { text = "x" });
      Assert.Equal(HttpStatusCode.ServiceUnavailable, response.StatusCode);
   }

   [Fact]
   public async Task ThePublishedCopyCheckLimitsAreTheValidatedOnes()
   {
      var model = await _client.GetFromJsonAsync<JsonElement>("/api/stories/model");
      var limits = model.GetProperty("capabilities").GetProperty("copyCheck");
      Assert.Equal(RequestLimits.MaxCopyCheckChars, limits.GetProperty("maxTextChars").GetInt32());
      Assert.Equal(RequestLimits.MinWindowChars, limits.GetProperty("windowChars").GetProperty("min").GetInt32());
      Assert.Equal(RequestLimits.MaxWindowChars, limits.GetProperty("windowChars").GetProperty("max").GetInt32());
      Assert.Equal(RequestLimits.DefaultWindowChars, limits.GetProperty("windowChars").GetProperty("default").GetInt32());
   }
}
