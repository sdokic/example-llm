using Llm.Stories.Api.Contracts;
using Llm.Stories.Api.Model;
using Llm.Stories.Core.Analysis;
using Llm.Stories.Core.Model;

namespace Llm.Stories.Api.Endpoints;

public static class AttentionEndpoints
{
   /// <summary>Decimals kept in every weight. With 5, a row of up to 128 weights sums to 1 within 128 x 5e-6 (under 1e-3); with 4 a real 126-token row was off by 0.0011.</summary>
   public const int Decimals = 5;

   public static void MapAttentionEndpoints(this IEndpointRouteBuilder app)
   {
      app.MapPost("/api/stories/attention", (AttentionRequest request, StoriesModelService m, CancellationToken ct) =>
         {
            if (m.Loaded is not { } loaded)
               return Validation.Unavailable(m);

            var config = loaded.Weights.Config;
            var text = request.Text ?? string.Empty;
            var errors = new Dictionary<string, string[]>();
            if (text.Length > RequestLimits.MaxTextChars)
               errors["text"] = [$"Text has {text.Length} characters but the limit is {RequestLimits.MaxTextChars}."];

            var block = request.Block ?? 0;
            if (block < 0 || block >= config.Blocks)
               errors["block"] = [$"Block must be between 0 and {config.Blocks - 1}."];

            var heads = request.Heads is { Length: > 0 } given ? given : Enumerable.Range(0, config.Heads).ToArray();
            if (heads.Any(h => h < 0 || h >= config.Heads))
               errors["heads"] = [$"Every head must be between 0 and {config.Heads - 1}."];
            else if (heads.Distinct().Count() != heads.Length)
               errors["heads"] = ["Each head can be listed once."];

            if (errors.Count > 0)
               return Validation.Problems(errors);

            var tokenizer = loaded.Tokenizer;
            var pieces = tokenizer.EncodePieces(text);
            var ids = pieces.SelectMany(p => p).ToArray();
            if (ids.Length > config.Context)
            {
               return Validation.Problems(new Dictionary<string, string[]>
               {
                  ["text"] = [$"The text is {ids.Length} tokens long; the model can look at {config.Context} at most."],
               });
            }

            var summaryRule = new AttentionRuleDto(AttentionSummary.FirstTokenThreshold, AttentionSummary.PreviousTokenThreshold, AttentionSummary.RuleText);
            if (ids.Length == 0)
               return TypedResults.Ok(new AttentionResponse(0, block, config.Blocks, config.Heads, [], [], summaryRule));

            // One forward pass over the text; the attention weights are the ones the model computed.
            var transformer = new StoriesTransformer(m.MatMul);
            var activations = new StoriesActivations(config, 1, ids.Length);
            ct.ThrowIfCancellationRequested();
            transformer.Forward(loaded.Weights, ids, 1, ids.Length, activations, lastOnly: true);

            var t = ids.Length;
            var buffer = activations.Blocks[block].Attention;
            var headDtos = new List<AttentionHeadDto>(heads.Length);
            foreach (var h in heads)
               headDtos.Add(Head(buffer.AsSpan(h * t * t, t * t), t, h));

            var tokenDtos = pieces
               .SelectMany((piece, index) => piece.Select(id => new AttentionTokenDto(id, m.Display[id], index)))
               .ToList();
            return TypedResults.Ok(new AttentionResponse(t, block, config.Blocks, config.Heads, tokenDtos, headDtos, summaryRule));
         })
         .WithName("StoriesAttention")
         .WithSummary("The attention weights of one block for a text (1 to the context length tokens): one square matrix per requested head, rounded to 5 decimals, read from one forward pass, with a rough label per head.")
         .Produces<AttentionResponse>()
         .ProducesValidationProblem()
         .ProducesProblem(StatusCodes.Status503ServiceUnavailable);
   }

   private static AttentionHeadDto Head(ReadOnlySpan<float> weights, int t, int head)
   {
      var rows = new double[t][];
      var top = new List<AttentionTopDto>(t);
      for (var i = 0; i < t; i++)
      {
         rows[i] = new double[t];
         var best = 0;
         for (var j = 0; j < t; j++)
         {
            rows[i][j] = Math.Round((double)weights[(i * t) + j], Decimals);
            if (weights[(i * t) + j] > weights[(i * t) + best])
               best = j;
         }

         top.Add(new AttentionTopDto(best, rows[i][best]));
      }

      var label = AttentionSummary.Label(weights, t);
      return new AttentionHeadDto(head, rows, top, label.Code, label.Description, Math.Round(label.MeanOnFirst, Decimals), Math.Round(label.MeanOnPrevious, Decimals));
   }
}
