using System.Text;
using System.Text.Json;
using Llm.Stories.Api.Contracts;
using Llm.Stories.Api.Model;
using Llm.Stories.Core.Model;
using Llm.Stories.Core.Sampling;

namespace Llm.Stories.Api.Endpoints;

public static class GenerateEndpoints
{
   public const string NdJson = "application/x-ndjson";

   private static readonly byte[] Newline = Encoding.UTF8.GetBytes("\n");

   public static void MapGenerateEndpoints(this IEndpointRouteBuilder app)
   {
      app.MapPost("/api/stories/generate", async (GenerateRequest request, StoriesModelService m, ILoggerFactory loggers, HttpContext http, CancellationToken ct) =>
         {
            if (m.Loaded is not { } loaded)
               return Validation.Unavailable(m);

            var (options, prompt, errors) = Validate(request, loaded.Tokenizer.VocabSize);
            if (errors.Count > 0)
               return Validation.Problems(errors);

            // At most a few generations at once; the next one fails fast instead of queueing.
            if (!m.Gate.Wait(0))
               return Validation.Busy();

            try
            {
               await Stream(http, loaded, m, prompt, options, loggers.CreateLogger("Llm.Stories.Api.Generate"), ct);
            }
            finally
            {
               m.Gate.Release();
            }

            return Results.Empty;
         })
         .WithName("StoriesGenerate")
         .WithSummary("Writes a story continuation and streams one JSON object per token (NDJSON): started, one step per token with the top candidates, then completed or error. The same request gives the same stream.")
         .Produces(StatusCodes.Status200OK, contentType: NdJson)
         .ProducesValidationProblem()
         .ProducesProblem(StatusCodes.Status503ServiceUnavailable);
   }

   private static (GenerationOptions Options, string Prompt, Dictionary<string, string[]> Errors) Validate(GenerateRequest request, int vocab)
   {
      var errors = new Dictionary<string, string[]>();
      var prompt = request.Prompt ?? string.Empty;
      if (prompt.Length > RequestLimits.MaxTextChars)
         errors["prompt"] = [$"Prompt has {prompt.Length} characters but the limit is {RequestLimits.MaxTextChars}."];

      var temperature = request.Temperature ?? RequestLimits.DefaultTemperature;
      if (!(temperature > 0 && temperature <= RequestLimits.MaxTemperature))
         errors["temperature"] = [$"Temperature must be above 0 and at most {RequestLimits.MaxTemperature}."];

      var topK = request.TopK ?? RequestLimits.DefaultTopK;
      if (topK < 0 || topK > vocab)
         errors["topK"] = [$"Top-k must be between 0 (no limit) and {vocab}."];

      var maxTokens = request.MaxTokens ?? RequestLimits.DefaultMaxTokens;
      if (maxTokens < RequestLimits.MinMaxTokens || maxTokens > RequestLimits.MaxMaxTokens)
         errors["maxTokens"] = [$"Max tokens must be between {RequestLimits.MinMaxTokens} and {RequestLimits.MaxMaxTokens}."];

      var seed = request.Seed ?? RequestLimits.DefaultSeed;
      if (seed < 0 || seed > RequestLimits.MaxSeed)
         errors["seed"] = [$"Seed must be a whole number between 0 and {RequestLimits.MaxSeed}."];

      var candidates = request.Candidates ?? RequestLimits.DefaultCandidates;
      if (candidates < 0 || candidates > RequestLimits.MaxCandidates)
         errors["candidates"] = [$"Candidates must be between 0 and {RequestLimits.MaxCandidates}."];

      return (new GenerationOptions(temperature, topK, seed, maxTokens, candidates), prompt, errors);
   }

   private static async Task Stream(HttpContext http, LoadedModel loaded, StoriesModelService m, string prompt, GenerationOptions options,
      ILogger logger, CancellationToken ct)
   {
      http.Response.ContentType = NdJson;
      var stream = http.Response.Body;
      var display = m.Display;
      var sampler = new StoriesSampler(new StoriesTransformer(m.MatMul), loaded.Tokenizer);

      try
      {
         var promptTokens = sampler.EncodePrompt(prompt).Select(id => new PromptTokenDto(id, display[id])).ToList();
         await WriteLineAsync(stream, new GenerateStartedDto("started", options.MaxTokens, loaded.Weights.Config.Context, promptTokens), ct);

         var text = new StringBuilder();
         var count = 0;
         var finish = FinishReason.Length;
         foreach (var token in sampler.Stream(loaded.Weights, prompt, options, reason => finish = reason, ct))
         {
            ct.ThrowIfCancellationRequested();
            text.Append(token.Text);
            if (token.Id < 0)
               continue; // text left over when the stream ended inside a character; part of the final text, not a step

            var candidates = (token.Candidates ?? [])
               .Select(c => new CandidateDto(c.TokenId, display[c.TokenId], c.Probability, c.KeptByTopK))
               .ToList();
            await WriteLineAsync(stream, new GenerateStepDto("step", count++, token.Id, display[token.Id], token.Text, token.VocabProbability, token.Probability, token.ContextStart, candidates), ct);
         }

         await WriteLineAsync(stream, new GenerateCompletedDto("completed", count, finish == FinishReason.EndOfStory ? "endOfStory" : "length", text.ToString()), ct);
      }
      catch (OperationCanceledException)
      {
         // The client left: no terminal record, nothing to report.
      }
      catch (Exception e)
      {
         logger.LogError(e, "Generation failed.");
         try
         {
            await WriteLineAsync(stream, new GenerateErrorDto("error", "generation_failed", "Generation failed. Try again."), CancellationToken.None);
         }
         catch (Exception)
         {
            // The connection is already gone.
         }
      }
   }

   private static async Task WriteLineAsync<T>(Stream stream, T record, CancellationToken ct)
   {
      await JsonSerializer.SerializeAsync(stream, record, JsonSerializerOptions.Web, ct);
      await stream.WriteAsync(Newline, ct);
      await stream.FlushAsync(ct);
   }
}
