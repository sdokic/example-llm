
using Llm.Stories.Api.Contracts;
using Llm.Stories.Api.Model;

namespace Llm.Stories.Api.Endpoints;

public static class TokenizerEndpoints
{
   public static void MapTokenizerEndpoints(this IEndpointRouteBuilder app)
   {
      app.MapPost("/api/stories/tokenize", (TokenizeRequest request, StoriesModelService m) =>
         {
            if (m.Loaded is not { } loaded)
               return Validation.Unavailable(m);

            var text = request.Text ?? string.Empty;
            if (text.Length > RequestLimits.MaxTextChars)
            {
               return Validation.Problems(new Dictionary<string, string[]>
               {
                  ["text"] = [$"Text has {text.Length} characters but the limit is {RequestLimits.MaxTextChars}."],
               });
            }

            var tokenizer = loaded.Tokenizer;
            var pieces = tokenizer.EncodePieces(text);
            var ids = pieces.SelectMany(p => p).ToArray();
            var tokens = pieces
               .SelectMany((piece, index) => piece.Select(id => new TokenDto(id, m.Display[id], tokenizer.ByteLength(id), id == tokenizer.EndId, index, BytesOf(tokenizer, id), KindOf(tokenizer, id))))
               .ToList();
            var perToken = ids.Length == 0 ? 0 : (double)text.Length / ids.Length;
            return TypedResults.Ok(new TokenizeResponse(tokens, text.Length, ids.Length, perToken, tokenizer.Decode(ids)));
         })
         .WithName("StoriesTokenize")
         .WithSummary("Cuts text into tokens: id, displayable text and byte length of each, the counts and the decoded text (equal to the input).")
         .Produces<TokenizeResponse>()
         .ProducesValidationProblem()
         .ProducesProblem(StatusCodes.Status503ServiceUnavailable);

      app.MapGet("/api/stories/vocabulary", (int? offset, int? limit, string? query, StoriesModelService m) =>
         {
            if (m.Loaded is not { } loaded)
               return Validation.Unavailable(m);

            var errors = new Dictionary<string, string[]>();
            var skip = offset ?? 0;
            var take = limit ?? RequestLimits.DefaultPageSize;
            if (skip < 0)
               errors["offset"] = ["Offset must be 0 or more."];
            if (take < 1 || take > RequestLimits.MaxPageSize)
               errors["limit"] = [$"Limit must be between 1 and {RequestLimits.MaxPageSize}."];
            if (query is not null && query.Length > RequestLimits.MaxQueryChars)
               errors["query"] = [$"Query has {query.Length} characters but the limit is {RequestLimits.MaxQueryChars}."];
            if (errors.Count > 0)
               return Validation.Problems(errors);

            var tokenizer = loaded.Tokenizer;
            var display = m.Display;
            var wantedId = int.TryParse(query, out var parsed) ? parsed : -1;
            var matches = Enumerable.Range(0, tokenizer.VocabSize)
               .Where(id => string.IsNullOrEmpty(query) || id == wantedId || display[id].Contains(query, StringComparison.Ordinal))
               .ToList();

            var merges = tokenizer.Merges;
            var items = matches.Skip(skip).Take(take).Select(id =>
            {
               var merged = id >= Llm.Stories.Core.Tokenization.BpeTokenizer.FirstMergeId;
               return new VocabularyItemDto(
                  id,
                  display[id],
                  tokenizer.ByteLength(id),
                  id == tokenizer.EndId,
                  merged ? merges[id - Llm.Stories.Core.Tokenization.BpeTokenizer.FirstMergeId].Left : null,
                  merged ? merges[id - Llm.Stories.Core.Tokenization.BpeTokenizer.FirstMergeId].Right : null,
                  BytesOf(tokenizer, id),
                  KindOf(tokenizer, id));
            }).ToList();

            return TypedResults.Ok(new VocabularyResponse(matches.Count, skip, take, items));
         })
         .WithName("StoriesVocabulary")
         .WithSummary("Pages through the vocabulary. query matches the displayable text (case sensitive substring) or an exact id.")
         .Produces<VocabularyResponse>()
         .ProducesValidationProblem()
         .ProducesProblem(StatusCodes.Status503ServiceUnavailable);
   }

   private static int[] BytesOf(Llm.Stories.Core.Tokenization.BpeTokenizer tokenizer, int id) =>
      [.. tokenizer.GetTokenBytes(id).Select(b => (int)b)];

   /// <summary><c>byte</c> (ids 0 to 255), <c>end</c> or <c>merge</c> (learned).</summary>
   private static string KindOf(Llm.Stories.Core.Tokenization.BpeTokenizer tokenizer, int id) =>
      id == tokenizer.EndId ? "end" : id < Llm.Stories.Core.Tokenization.BpeTokenizer.ByteCount ? "byte" : "merge";
}
