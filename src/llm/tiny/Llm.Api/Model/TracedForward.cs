using Llm.Api.Contracts;
using Llm.Core.Model;

namespace Llm.Api.Model;

/// <summary>
/// Runs one traced forward pass and maps it to the response shape. Shared by <c>/api/forward</c> and <c>/api/experiment</c>
/// so the baseline of an experiment can never differ from a plain forward pass. Contains no model math.
/// </summary>
internal static class TracedForward
{
    public static ForwardResponse Run(ModelService m, Transformer transformer, int[] tokens, ForwardOptions? options = null, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        var trace = new ForwardTrace();
        transformer.Forward(tokens, trace, options, cancellationToken);
        cancellationToken.ThrowIfCancellationRequested();
        return new ForwardResponse(
            tokens,
            tokens.Select(m.Tokenizer.TokenText).ToArray(),
            trace.Entries.Select(e => TensorDto.From(e.Key, e.Value)).ToList());
    }
}
