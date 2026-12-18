using System.Text;
using Llm.Stories.Api.Contracts;
using Llm.Stories.Api.Model;
using Llm.Stories.Core.Model;
using Llm.Stories.Core.Sampling;
using Llm.Stories.Core.Tokenization;

namespace Llm.Stories.Api.Endpoints;

public static class NextEndpoints
{
   public static void MapNextEndpoints(this IEndpointRouteBuilder app)
   {
      app.MapPost("/api/stories/next", (NextRequest request, StoriesModelService m) =>
         {
            if (m.Loaded is not { } loaded)
               return Validation.Unavailable(m);

            var config = loaded.Weights.Config;
            var errors = new Dictionary<string, string[]>();
            var text = request.Text ?? string.Empty;
            if (text.Length > RequestLimits.MaxTextChars)
               errors["text"] = [$"Text has {text.Length} characters but the limit is {RequestLimits.MaxTextChars}."];

            var temperature = request.Temperature ?? RequestLimits.DefaultTemperature;
            if (!(temperature > 0 && temperature <= RequestLimits.MaxTemperature))
               errors["temperature"] = [$"Temperature must be above 0 and at most {RequestLimits.MaxTemperature}."];

            var topK = request.TopK ?? RequestLimits.DefaultTopK;
            if (topK < 0 || topK > config.Vocab)
               errors["topK"] = [$"Top-k must be between 0 (no limit) and {config.Vocab}."];

            var candidates = request.Candidates ?? RequestLimits.DefaultNextCandidates;
            if (candidates < 1 || candidates > RequestLimits.MaxNextCandidates)
               errors["candidates"] = [$"Candidates must be between 1 and {RequestLimits.MaxNextCandidates}."];

            var picked = request.PickedTokenIds ?? [];
            if (picked.Length > config.Context)
               errors["pickedTokenIds"] = [$"At most {config.Context} tokens can be picked (the context length)."];
            else if (picked.Any(id => id < 0 || id >= config.Vocab))
               errors["pickedTokenIds"] = [$"Every picked token id must be between 0 and {config.Vocab - 1}."];

            var seed = request.Draw?.Seed ?? RequestLimits.DefaultSeed;
            if (request.Draw is not null && (seed < 0 || seed > RequestLimits.MaxSeed))
               errors["seed"] = [$"Seed must be a whole number between 0 and {RequestLimits.MaxSeed}."];

            if (errors.Count > 0)
               return Validation.Problems(errors);

            var tokenizer = loaded.Tokenizer;
            var sampler = new StoriesSampler(new StoriesTransformer(m.MatMul), tokenizer);
            var ids = new List<int>(sampler.EncodePrompt(text));
            ids.AddRange(picked);

            var logits = sampler.NextLogits(loaded.Weights, ids, out var contextStart);
            var distribution = NextTokenDistribution.Describe(logits, temperature, topK, candidates);

            NextDrawnDto? drawn = null;
            var after = picked;
            if (request.Draw is not null)
            {
               var draw = StoriesSampler.DrawFirst(logits, temperature, topK, seed);
               drawn = new NextDrawnDto(draw.TokenId, m.Display[draw.TokenId], draw.Probability, draw.SampledProbability, BytesOf(tokenizer, draw.TokenId));
               after = [.. picked, draw.TokenId];
            }

            var (textSoFar, pending) = TextSoFar(tokenizer, text, after);
            var list = distribution.Candidates
               .Select(c => new NextCandidateDto(c.TokenId, m.Display[c.TokenId], c.Probability, c.KeptByTopK, c.SampledProbability, BytesOf(tokenizer, c.TokenId)))
               .ToList();
            return TypedResults.Ok(new NextResponse(ids.Count, contextStart, list, distribution.OtherProbability, distribution.EntropyBits, distribution.KeptCount, textSoFar, pending, drawn));
         })
         .WithName("StoriesNext")
         .WithSummary("The distribution of the next token after a text (and optional picked tokens): the most likely tokens with probabilities, the rest, entropy, and optionally one seeded draw. The same request gives the same response.")
         .Produces<NextResponse>()
         .ProducesValidationProblem()
         .ProducesProblem(StatusCodes.Status503ServiceUnavailable);
   }

   public static void MapDecodeEndpoint(this IEndpointRouteBuilder app)
   {
      app.MapPost("/api/stories/decode", (DecodeRequest request, StoriesModelService m) =>
         {
            if (m.Loaded is not { } loaded)
               return Validation.Unavailable(m);

            var config = loaded.Weights.Config;
            var ids = request.TokenIds ?? [];
            var errors = new Dictionary<string, string[]>();
            if (ids.Length > config.Context)
               errors["tokenIds"] = [$"At most {config.Context} tokens can be decoded (the context length)."];
            else if (ids.Any(id => id < 0 || id >= config.Vocab))
               errors["tokenIds"] = [$"Every token id must be between 0 and {config.Vocab - 1}."];
            if (errors.Count > 0)
               return Validation.Problems(errors);

            var (text, pending) = TextSoFar(loaded.Tokenizer, string.Empty, ids);
            return TypedResults.Ok(new DecodeResponse(text, pending));
         })
         .WithName("StoriesDecode")
         .WithSummary("The text of a token sequence (for example the window of tokens the model saw at one step). A character split at the end is not included; its bytes are counted as pending.")
         .Produces<DecodeResponse>()
         .ProducesValidationProblem()
         .ProducesProblem(StatusCodes.Status503ServiceUnavailable);
   }

   /// <summary>The typed text followed by the text of the picked tokens. A character split across picked tokens
   /// appears only when complete; its bytes so far are counted as pending.</summary>
   private static (string Text, int PendingBytes) TextSoFar(BpeTokenizer tokenizer, string text, IReadOnlyList<int> picked)
   {
      var decoder = tokenizer.CreateDecoder();
      var result = new StringBuilder(text);
      var bytes = 0;
      var decodedBytes = 0;
      foreach (var id in picked)
      {
         bytes += tokenizer.ByteLength(id);
         var piece = decoder.Append(id);
         decodedBytes += Encoding.UTF8.GetByteCount(piece);
         result.Append(piece);
      }

      return (result.ToString(), Math.Max(0, bytes - decodedBytes));
   }

   private static int[] BytesOf(BpeTokenizer tokenizer, int id) => [.. tokenizer.GetTokenBytes(id).Select(b => (int)b)];
}
