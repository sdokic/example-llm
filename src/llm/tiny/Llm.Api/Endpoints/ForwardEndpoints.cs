using Llm.Api.Contracts;
using Llm.Api.Model;
using Llm.Core.Model;

namespace Llm.Api.Endpoints;

public static class ForwardEndpoints
{
    public static void MapForwardEndpoints(this IEndpointRouteBuilder app)
    {
        app.MapPost("/api/forward", (ForwardRequest request, ModelService m, CancellationToken cancellationToken) =>
            {
                cancellationToken.ThrowIfCancellationRequested();
                var text = request.Text;
                if (string.IsNullOrEmpty(text))
                {
                    return Validation.Problem("text", "Text must not be empty.");
                }

                var bad = m.Tokenizer.FindUnsupported(text);
                if (bad >= 0)
                {
                    return Validation.Problem("text", $"Character '{text[bad]}' at index {bad} is not in the vocabulary (a-z, space, period).");
                }

                var tokens = m.Tokenizer.Encode(text);
                if (tokens.Length > m.Config.ContextLength)
                {
                    return Validation.Problem("text", $"Text has {tokens.Length} characters but the context length is {m.Config.ContextLength}.");
                }

                return Results.Ok(TracedForward.Run(m, m.Transformer, tokens, cancellationToken: cancellationToken));
            })
            .WithName("Forward")
            .WithSummary("Runs the model on the text and returns every intermediate value as named, shaped tensors.")
            .Produces<ForwardResponse>()
            .ProducesValidationProblem();
    }
}
