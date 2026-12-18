using System.Net.Http.Json;
using System.Text.Json;
using Llm.Stories.Api.Model;
using Llm.Stories.Trainer;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Mvc.Testing;
using Microsoft.Extensions.Configuration;

namespace Llm.Stories.Api.Tests;

/// <summary>Skips, with a stated reason, when the trained model is not in <c>data/stories/</c>.</summary>
public sealed class RealModelFactAttribute : FactAttribute
{
   public RealModelFactAttribute()
   {
      if (RealModel.Directory() is null)
         Skip = "data/stories/tokenizer.json and weights.bin not found; make them with train-tokenizer and train (see data/stories/README.md).";
   }
}

internal static class RealModel
{
   public static string? Directory()
   {
      for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
      {
         var stories = Path.Combine(dir.FullName, "data", "stories");
         if (File.Exists(Path.Combine(stories, "tokenizer.json")) && File.Exists(Path.Combine(stories, "weights.bin")))
            return stories;
      }

      return null;
   }
}

/// <summary>The trained 1.3M-parameter model through the API, compared with the command line.</summary>
[Trait("Category", "RealData")]
public class RealModelSmokeTests
{
   [RealModelFact]
   public async Task TheRealModelLoadsAndTheFirstTokensEqualTheGenerateCommand()
   {
      var stories = RealModel.Directory()!;
      using var factory = new WebApplicationFactory<Program>().WithWebHostBuilder(builder =>
         builder.ConfigureAppConfiguration((_, c) => c.AddInMemoryCollection(new Dictionary<string, string?>
         {
            ["Stories:TokenizerPath"] = Path.Combine(stories, "tokenizer.json"),
            ["Stories:WeightsPath"] = Path.Combine(stories, "weights.bin"),
            ["Stories:ManagedMultiply"] = "true",
         })));
      var client = factory.CreateClient();

      var status = await client.GetFromJsonAsync<JsonElement>("/api/stories/status");
      Assert.True(status.GetProperty("available").GetBoolean());
      var model = await client.GetFromJsonAsync<JsonElement>("/api/stories/model");
      Assert.True(model.GetProperty("parameters").GetProperty("total").GetInt32() > 1_000_000);

      const string prompt = "Once upon a time, a little dog";
      var response = await client.PostAsJsonAsync("/api/stories/generate", new { prompt, seed = 42, temperature = 0.8, topK = 40, maxTokens = 20 });
      var records = (await response.Content.ReadAsStringAsync()).Split('\n', StringSplitOptions.RemoveEmptyEntries).Select(l => JsonDocument.Parse(l).RootElement).ToArray();
      var apiText = records[^1].GetProperty("text").GetString();

      var output = new StringWriter();
      var code = Cli.Run(
         ["generate", "--weights", Path.Combine(stories, "weights.bin"), "--tokenizer", Path.Combine(stories, "tokenizer.json"), "--prompt", prompt,
          "--seed", "42", "--temperature", "0.8", "--top-k", "40", "--max-tokens", "20", "--managed"],
         output,
         new StringWriter());

      Assert.Equal(0, code);
      var printed = output.ToString();
      Assert.Equal(printed[..printed.LastIndexOf(output.NewLine + "[", StringComparison.Ordinal)], prompt + apiText);
      Assert.Equal(RequestLimits.DefaultCandidates, records[1].GetProperty("candidates").GetArrayLength());
   }
}
