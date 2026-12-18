using System.Text.Json;
using Llm.Stories.Api.Contracts;
using Llm.Stories.Api.Model;
using Llm.Stories.Core.Analysis;
using Llm.Stories.Core.Model;
using Llm.Stories.Core.Training;

namespace Llm.Stories.Api.Endpoints;

public static class TrainingEndpoints
{
   public static void MapTrainingEndpoints(this IEndpointRouteBuilder app)
   {
      app.MapGet("/api/stories/training-run", (StoriesModelService m, StoriesFiles files) =>
         {
            if (m.Loaded is null)
               return Validation.Unavailable(m);
            return TypedResults.Ok(ReadRun(files));
         })
         .WithName("StoriesTrainingRun")
         .WithSummary("The recorded training run: options and results from the final checkpoint header and the log rows from train-log.csv. When the files are missing, says which and how to make them.")
         .Produces<TrainingRunResponse>()
         .ProducesProblem(StatusCodes.Status503ServiceUnavailable);

      app.MapPost("/api/stories/copy-check", (CopyCheckRequest request, StoriesModelService m, StoriesFiles files, SliceCache cache, CancellationToken ct) =>
         {
            if (m.Loaded is null)
               return Validation.Unavailable(m);

            var text = request.Text ?? string.Empty;
            var window = request.WindowChars ?? RequestLimits.DefaultWindowChars;
            var errors = new Dictionary<string, string[]>();
            if (text.Length > RequestLimits.MaxCopyCheckChars)
               errors["text"] = [$"Text has {text.Length} characters but the limit is {RequestLimits.MaxCopyCheckChars}."];
            if (window < RequestLimits.MinWindowChars || window > RequestLimits.MaxWindowChars)
               errors["windowChars"] = [$"Window must be between {RequestLimits.MinWindowChars} and {RequestLimits.MaxWindowChars} characters."];
            if (errors.Count > 0)
               return Validation.Problems(errors);

            if (!m.Gate.Wait(0))
               return Validation.Busy();

            try
            {
               var slice = cache.Get(files.SlicePath);
               if (slice is null)
               {
                  return Results.Problem(
                     title: "Training slice not available",
                     detail: $"The training slice {Path.GetFileName(files.SlicePath)} was not found.",
                     statusCode: StatusCodes.Status503ServiceUnavailable,
                     extensions: new Dictionary<string, object?> { ["code"] = "slice-unavailable", ["howToFix"] = StoriesFiles.SliceFix });
               }

               var result = CopyCheck.Run(text, slice, window, ct);
               return TypedResults.Ok(new CopyCheckResponse(
                  text.Length,
                  window,
                  result.Windows,
                  result.MatchingWindows,
                  result.LongestPassage,
                  result.LongestPassageText,
                  result.CopiedRanges.Select(r => new CopiedRangeDto(r.Start, r.Length)).ToList()));
            }
            finally
            {
               m.Gate.Release();
            }
         })
         .WithName("StoriesCopyCheck")
         .WithSummary("Searches every window of the text in the training slice and returns the counts, the longest copied passage and the merged ranges of the text that lie inside a passage found in the slice (UTF-16 code units).")
         .Produces<CopyCheckResponse>()
         .ProducesValidationProblem()
         .ProducesProblem(StatusCodes.Status503ServiceUnavailable);
   }

   private static TrainingRunResponse ReadRun(StoriesFiles files)
   {
      static TrainingRunResponse Missing(string code, string reason) => new(false, code, reason, StoriesFiles.TrainFix, null);

      if (!File.Exists(files.CheckpointPath))
         return Missing("checkpoint-missing", $"The checkpoint {Path.GetFileName(files.CheckpointPath)} was not found, so the settings and results of the run are not known.");
      if (!File.Exists(files.TrainLogPath))
         return Missing("log-missing", $"The log {Path.GetFileName(files.TrainLogPath)} was not found, so the loss curve is not known.");

      CheckpointHeader header;
      try
      {
         header = CheckpointFormat.ReadHeader(files.CheckpointPath);
      }
      catch (Exception e) when (e is InvalidDataException or IOException)
      {
         return Missing("checkpoint-invalid", e.Message);
      }

      TrainLogReader.Result log;
      try
      {
         log = TrainLogReader.Read(files.TrainLogPath);
      }
      catch (Exception e) when (e is InvalidDataException or IOException)
      {
         return Missing("log-invalid", e.Message);
      }

      var o = header.Options;
      var config = header.Config;
      var perStep = o.Batch * config.Context;
      var run = new TrainingRunDto(
         new StoriesConfigDto(config.Blocks, config.DModel, config.Heads, config.HeadSize, config.FeedForward, config.Context, config.Vocab),
         new TrainingOptionsDto(o.Seed, o.Steps, o.Batch, o.LearningRate, o.ResolvedWarmupSteps, o.MinLearningRateFraction, o.Beta1, o.Beta2, o.Epsilon, o.ClipNorm, o.EvalEvery, o.EvalWindows),
         header.Step,
         perStep,
         (long)perStep * header.Step,
         header.InitialValidationLoss,
         header.LastValidationLoss,
         header.LastTrainLoss,
         Math.Log(config.Vocab),
         Math.Exp(header.InitialValidationLoss),
         Math.Exp(header.LastValidationLoss),
         config.Vocab,
         header.ElapsedSeconds,
         header.TokenizerIdentity,
         new StoriesSpec(config).Total,
         ReadTokenInfo(files.TrainTokensInfoPath),
         ReadTokenInfo(files.ValidTokensInfoPath),
         log.Rows,
         log.Skipped,
         log.Truncated);
      return new TrainingRunResponse(true, null, null, [], run);
   }

   /// <summary>Story and token counts from a <c>.tokens.json</c> file, or null when it is missing or unreadable.</summary>
   private static TokenFileDto? ReadTokenInfo(string path)
   {
      try
      {
         if (!File.Exists(path))
            return null;
         using var document = JsonDocument.Parse(File.ReadAllText(path));
         var root = document.RootElement;
         int? stories = root.TryGetProperty("stories", out var s) && s.TryGetInt32(out var si) ? si : null;
         long? tokens = root.TryGetProperty("tokens", out var t) && t.TryGetInt64(out var ti) ? ti : null;
         return new TokenFileDto(stories, tokens);
      }
      catch (Exception e) when (e is JsonException or IOException)
      {
         return null;
      }
   }
}
