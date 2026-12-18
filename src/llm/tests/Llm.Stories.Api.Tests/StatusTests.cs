using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using Llm.Stories.Core.Model;

namespace Llm.Stories.Api.Tests;

public class StatusTests
{
   private static async Task<JsonElement> Status(StoriesApiFactory factory)
   {
      var response = await factory.CreateClient().GetAsync("/api/stories/status");
      Assert.Equal(HttpStatusCode.OK, response.StatusCode);
      return await response.Content.ReadFromJsonAsync<JsonElement>();
   }

   private static string[] Codes(JsonElement status) =>
      status.GetProperty("problems").EnumerateArray().Select(p => p.GetProperty("code").GetString()!).ToArray();

   [Fact]
   public async Task AValidModelIsAvailableAndSaysWhatItLoaded()
   {
      using var factory = new StoriesApiFactory();
      var status = await Status(factory);

      Assert.True(status.GetProperty("available").GetBoolean());
      Assert.Empty(status.GetProperty("problems").EnumerateArray());
      Assert.Empty(status.GetProperty("howToFix").EnumerateArray());

      var model = status.GetProperty("model");
      Assert.Equal(factory.Tokenizer.Identity, model.GetProperty("tokenizerIdentity").GetString());
      Assert.Equal(new StoriesSpec(factory.Weights.Config).Total, model.GetProperty("parameterCount").GetInt32());
      Assert.Equal(new FileInfo(factory.WeightsPath).Length, model.GetProperty("weightsBytes").GetInt64());
      Assert.Equal(new FileInfo(factory.TokenizerPath).Length, model.GetProperty("tokenizerBytes").GetInt64());
   }

   [Fact]
   public async Task WithNoFilesTheAppStartsAndSaysWhatToRun()
   {
      using var factory = new StoriesApiFactory(Fixture.NoFiles);
      var status = await Status(factory);

      Assert.False(status.GetProperty("available").GetBoolean());
      Assert.Equal(["tokenizer-missing", "weights-missing"], Codes(status));
      var fix = string.Join("\n", status.GetProperty("howToFix").EnumerateArray().Select(e => e.GetString()));
      Assert.Contains("make-slices", fix);
      Assert.Contains("train-tokenizer", fix);
      Assert.Contains("encode", fix);
      Assert.Contains(" train ", fix);
      Assert.Equal(JsonValueKind.Null, status.GetProperty("model").ValueKind);
   }

   [Fact]
   public async Task OnlyTheWeightsMissingAsksOnlyForTraining()
   {
      using var factory = new StoriesApiFactory(Fixture.OnlyTokenizer);
      var status = await Status(factory);

      Assert.Equal(["weights-missing"], Codes(status));
      var fix = string.Join("\n", status.GetProperty("howToFix").EnumerateArray().Select(e => e.GetString()));
      Assert.DoesNotContain("make-slices", fix);
      Assert.Contains(" train ", fix);
   }

   [Fact]
   public async Task WeightsMadeForAnotherTokenizerAreReportedAsAMismatch()
   {
      using var factory = new StoriesApiFactory(Fixture.WeightsOfAnotherTokenizer);
      var status = await Status(factory);

      Assert.False(status.GetProperty("available").GetBoolean());
      Assert.Equal(["identity-mismatch"], Codes(status));
      Assert.Contains(factory.Tokenizer.Identity, status.GetProperty("problems")[0].GetProperty("message").GetString());
   }

   [Fact]
   public async Task AnUnreadableTokenizerFileIsReportedAndTheWeightsAreNotTrusted()
   {
      using var factory = new StoriesApiFactory(Fixture.BrokenTokenizer);
      var status = await Status(factory);

      Assert.False(status.GetProperty("available").GetBoolean());
      Assert.Equal(["tokenizer-invalid"], Codes(status));
   }

   [Fact]
   public async Task ATruncatedWeightsFileIsReported()
   {
      using var factory = new StoriesApiFactory(Fixture.TruncatedWeights);
      var status = await Status(factory);

      Assert.Equal(["weights-invalid"], Codes(status));
      Assert.Contains("truncated", status.GetProperty("problems")[0].GetProperty("message").GetString());
   }

   [Theory]
   [InlineData(Fixture.NoFiles)]
   [InlineData(Fixture.WeightsOfAnotherTokenizer)]
   [InlineData(Fixture.TruncatedWeights)]
   public async Task EveryModelEndpointAnswers503WithTheSameProblemCodes(Fixture fixture)
   {
      using var factory = new StoriesApiFactory(fixture);
      var client = factory.CreateClient();
      var expected = Codes(await Status(factory));

      var responses = new[]
      {
         await client.GetAsync("/api/stories/model"),
         await client.PostAsJsonAsync("/api/stories/tokenize", new { text = "hi" }),
         await client.GetAsync("/api/stories/vocabulary"),
         await client.PostAsJsonAsync("/api/stories/generate", new { prompt = "hi" }),
      };

      foreach (var response in responses)
      {
         Assert.Equal(HttpStatusCode.ServiceUnavailable, response.StatusCode);
         var problem = await response.Content.ReadFromJsonAsync<JsonElement>();
         Assert.Equal("Model not available", problem.GetProperty("title").GetString());
         Assert.Equal(expected[0], problem.GetProperty("code").GetString());
         Assert.Equal(expected, problem.GetProperty("problems").EnumerateArray().Select(p => p.GetProperty("code").GetString()!).ToArray());
         Assert.NotEmpty(problem.GetProperty("howToFix").EnumerateArray());
      }
   }

   [Fact]
   public async Task TheRootAnswersWithoutAModel()
   {
      using var factory = new StoriesApiFactory(Fixture.NoFiles);
      Assert.Equal("Llm.Stories.Api", await factory.CreateClient().GetStringAsync("/"));
   }
}
